"""Local app: plot the dev CER (and eval / training loss) of one or several training logs while they are written.

    python -m transaljam track models/byt5-aug/train.log models/rnn-aug/train.log --ood results/tables/ood_table.tsv          # then open http://127.0.0.1:8765
    python -m transaljam track run_a/train.log:plain run_b/train.log:augmented --port 9000

Standard library only; it serves on 127.0.0.1 (--host 0.0.0.0 for the local network), re-reads the logs on every refresh (every 10 s in the page) and understands
  * the Trainer lines of ``transaljam.seq2seq`` (ByT5, mT5):  {'eval_loss': '0.04', 'eval_cer': '0.12', 'epoch': '3'}, or
    eval_dev_* (synthetic dev) and eval_ms_* (39 manuscript lines) when both are evaluated
  * the training loss lines:                             {'loss': '0.09', ..., 'epoch': '9.988'}
"""
import argparse
import ast
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DICT = re.compile(r"\{'[^{}]*\}")
OLD_EPOCH = re.compile(r"== epoch (\d+): val loss ([\d.]+)(?: \| dev CER ([\d.]+))?")


def parse(paths) -> dict:
    """{'eval': [{epoch, loss?, cer?, ms_cer?}], 'train': [{epoch, loss}]} of one or several logs (a missing file is skipped)."""
    evals, train = {}, []
    text = ""
    for path in ([paths] if isinstance(paths, Path) else paths):
        try:
            text += "\n" + path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    for raw in DICT.findall(text):
        try:
            obj = ast.literal_eval(raw)
            d = {k: float(v) for k, v in obj.items()}
        except (ValueError, SyntaxError, AttributeError, TypeError):      # not a dict of numbers: skip
            continue
        epoch = d.get("epoch")
        if epoch is None:
            continue
        names = {"eval_loss": "loss", "eval_cer": "cer",              # older logs, one dev set
                 "eval_dev_loss": "loss", "eval_dev_cer": "cer",      # synthetic dev
                 "eval_ms_loss": "ms_loss", "eval_ms_cer": "ms_cer",  # the 39 manuscript lines
                 "eval_ood_cer": "ood_cer", "eval_ood_purged_cer": "ood_purged_cer"}  # corpus_OOD, as is / without ه (computed afterwards)
        found = {names[k]: v for k, v in d.items() if k in names}
        if found:
            evals.setdefault(epoch, {"epoch": epoch}).update(found)
        elif "loss" in d:
            train.append({"epoch": epoch, "loss": d["loss"]})
    for epoch, loss, cer in OLD_EPOCH.findall(text):
        e = evals.setdefault(float(epoch), {"epoch": float(epoch)})
        e["loss"] = float(loss)
        if cer:
            e["cer"] = float(cer)
    return {"eval": [evals[k] for k in sorted(evals)], "train": train}


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Dev CER tracker</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--mut:#6b6b66;--line:#e2e1da;--card:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ecebe4;--mut:#9a9a92;--line:#33332e;--card:#1e1e1b}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}main{max-width:980px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:20px;margin:0}h2{font-size:15px;margin:22px 0 6px}.sub{color:var(--mut);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
svg{width:100%;height:auto;display:block}svg text{fill:var(--mut);font:11px system-ui}.grid{stroke:var(--line)}
.key span{margin-right:16px;font-size:13px}.key i{display:inline-block;width:14px;height:3px;margin-right:6px;vertical-align:middle;border-radius:2px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}th,td{padding:4px 8px;text-align:right;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
</style></head><body><main>
<h1>Dev CER tracker</h1><div class="sub" id="status">loading...</div>
<h2>Dev CER per epoch (lower is better)</h2><div class="card"><div class="key" id="key"></div><div id="cer"></div></div>
<h2>Manuscript dev CER per epoch (39 real lines)</h2><div class="card"><div id="ms"></div></div>
<h2>Out-of-domain test (corpus_OOD, final test set; every line scored, including the starred passages)</h2><div class="card"><table id="ood"></table></div>
<h2>Eval loss per epoch</h2><div class="card"><div id="loss"></div></div>
<h2>Training loss (log scale)</h2><div class="card"><div id="train"></div></div>
<h2>Best epoch per run</h2><div class="card"><table id="tab"></table></div>
</main><script>
const COL=["#0072b2","#d55e00","#009e73","#cc79a7","#e69f00","#7b3294","#666666","#8c564b"];   // colour-blind safe, one blue only
const NS="http://www.w3.org/2000/svg";
function chart(el,series,{log=false,pts=true}={}){
 el.innerHTML="";const all=series.flatMap(s=>s.pts);if(!all.length){el.textContent="no data yet";el.className="sub";return}
 const W=900,H=300,L=60,R=16,T=10,B=30,xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
 const f=v=>log?Math.log10(v):v;let x0=0,x1=Math.max(...xs,1),y0=Math.min(...ys),y1=Math.max(...ys);
 if(!log){y0=Math.min(0,y0);y1*=1.1}else{y0=y0/1.5;y1*=1.5}if(y1===y0)y1=y0+1;
 const X=x=>L+(x-x0)/(x1-x0)*(W-L-R),Y=y=>T+(1-(f(y)-f(y0))/(f(y1)-f(y0)))*(H-T-B);
 const svg=document.createElementNS(NS,"svg");svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
 const add=(n,a,t)=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;svg.appendChild(e);return e};
 const ticks=log?Array.from({length:6},(_,i)=>Math.exp(Math.log(y0)+(Math.log(y1)-Math.log(y0))*i/5)):Array.from({length:6},(_,i)=>y0+(y1-y0)*i/5);
 for(const v of ticks){add("line",{x1:L,x2:W-R,y1:Y(v),y2:Y(v),class:"grid"});add("text",{x:L-6,y:Y(v)+4,"text-anchor":"end"},v>=1?v.toFixed(2):v.toPrecision(2))}
 for(let e=0;e<=Math.ceil(x1);e+=Math.max(1,Math.ceil(x1/12)))add("text",{x:X(e),y:H-10,"text-anchor":"middle"},e);
 add("text",{x:(L+W)/2,y:H,"text-anchor":"middle"},"epoch");
 series.forEach((s,i)=>{if(!s.pts.length)return;add("polyline",{points:s.pts.map(p=>X(p[0])+","+Y(p[1])).join(" "),fill:"none",stroke:COL[i%COL.length],"stroke-width":1.8,"stroke-dasharray":i>=4?"7 4":"none"});
  if(pts)for(const p of s.pts)add("circle",{cx:X(p[0]),cy:Y(p[1]),r:3.5,fill:COL[i%COL.length]})});
 el.appendChild(svg)}
async function draw(){
 const D=await (await fetch("data.json",{cache:"no-store"})).json();const runs=D.runs;
 document.getElementById("status").textContent="updated "+new Date().toLocaleTimeString()+" - "+runs.map(r=>r.name+": "+r.eval.length+" evals").join(", ");
 document.getElementById("key").innerHTML=runs.map((r,i)=>`<span><i style="background:${i>=4?`repeating-linear-gradient(90deg,${COL[i%COL.length]} 0 7px,transparent 7px 11px)`:COL[i%COL.length]}"></i>${r.name}</span>`).join("");
 chart(document.getElementById("cer"),runs.map(r=>({pts:r.eval.filter(e=>e.cer!=null).map(e=>[e.epoch,e.cer])})));
 chart(document.getElementById("ms"),runs.map(r=>({pts:r.eval.filter(e=>e.ms_cer!=null).map(e=>[e.epoch,e.ms_cer])})));
 fetch("ood.json",{cache:"no-store"}).then(r=>r.json()).then(R=>{const pc=v=>(100*v).toFixed(1)+"%";
  const G=["Rule-based (no training)","Non-augmented data","Augmented data","Prompt with examples (zero-shot)"],
   grp=m=>m=="Rulebase"?0:/original data|ByT5 base/.test(m)?1:/Claude|Mistral|Qwen/.test(m)?3:2,
   names=[...new Set(R.map(r=>r.model))].filter(m=>!/avg/.test(m)),g=(m,p,d)=>R.find(r=>r.model==m&&r.purged==p&&r.diacritics==d);
  const row=m=>{const a=g(m,"False","False"),b=g(m,"False","True"),c=g(m,"True","False");
   return `<tr><td>${m.replace(" (best epoch)","").replace(" original data","")}</td><td>${pc(a.cer)}</td><td>${b?pc(b.cer):"-"}</td><td>${pc(a.wer)}</td><td>${pc(a.ser)}</td><td>${a.missed} / ${a.extra}</td></tr>`};
  document.getElementById("ood").innerHTML=R.length?"<tr><th>Model</th><th>CER</th><th>CER with diacritics</th><th>WER</th><th>space error rate</th><th>missed / extra spaces</th></tr>"+G.map((t,k)=>{const ms=names.filter(m=>grp(m)==k);return ms.length?`<tr><th colspan="6" style="text-align:left;background:var(--bg)">${t}</th></tr>`+ms.map(row).join(""):""}).join(""):"<tr><td>no results file (--ood)</td></tr>"});
 chart(document.getElementById("loss"),runs.map(r=>({pts:r.eval.filter(e=>e.loss!=null).map(e=>[e.epoch,e.loss])})));
 chart(document.getElementById("train"),runs.map(r=>({pts:r.train.filter(p=>p.loss>0).map(p=>[p.epoch,p.loss])})),{log:true,pts:false});
 document.getElementById("tab").innerHTML="<tr><th>Run</th><th>best dev CER</th><th>at epoch</th><th>last dev CER</th><th>last manuscript CER</th><th>best eval loss</th><th>at epoch</th></tr>"+runs.map(r=>{
  const c=r.eval.filter(e=>e.cer!=null),l=r.eval.filter(e=>e.loss!=null);const bc=c.length?c.reduce((a,b)=>b.cer<a.cer?b:a):null,bl=l.length?l.reduce((a,b)=>b.loss<a.loss?b:a):null;
  return `<tr><td>${r.name}</td><td>${bc?bc.cer.toFixed(4):"-"}</td><td>${bc?bc.epoch:"-"}</td><td>${c.length?c.at(-1).cer.toFixed(4):"-"}</td><td>${(m=>m.length?m.at(-1).ms_cer.toFixed(4):"-")(r.eval.filter(e=>e.ms_cer!=null))}</td><td>${bl?bl.loss.toFixed(4):"-"}</td><td>${bl?bl.epoch:"-"}</td></tr>`}).join("")}
draw();setInterval(()=>{if(!document.hidden&&document.hasFocus())draw()},10000);   // no refresh while the tab is hidden or not in focus
addEventListener("focus",draw);document.addEventListener("visibilitychange",()=>{if(!document.hidden)draw()});
</script></body></html>"""


def read_ood(path):
    """Rows of the results TSV (model, purged, diacritics, cer, wer, ser, missed, extra) as dicts of numbers / strings."""
    if not path or not Path(path).exists():
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    rows = [dict(zip(head, l.split("\t"))) for l in lines[1:] if l.strip()]
    return [{k: (v if k in ("model", "purged", "diacritics") else float(v)) for k, v in r.items()} for r in rows]


def make_handler(logs: list, ood=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] == "/data.json":
                body = json.dumps({"runs": [{"name": name, **parse(path)} for name, path in logs]}).encode()
                kind = "application/json"
            elif self.path.split("?")[0] == "/ood.json":                # final test results, re-read at every request
                body, kind = json.dumps(read_ood(ood)).encode(), "application/json"
            elif self.path.split("?")[0] in ("/", "/index.html"):
                body, kind = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):          # quiet
            pass
    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="train.log files, optionally PATH[+PATH2...]:NAME")
    ap.add_argument("--ood", default=None, help="TSV of final test results: model, purged, diacritics, cer, wer, ser, missed, extra")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve on the local network (no authentication)")
    a = ap.parse_args(argv)
    logs = []
    for item in a.logs:
        path, _, name = item.partition(":")
        files = [Path(x) for x in path.split("+")]        # several logs for one run: a.log+b.log:name
        logs.append((name or files[0].parent.name or path, files))
    server = HTTPServer((a.host, a.port), make_handler(logs, a.ood))
    print(f"http://{a.host}:{a.port}  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
