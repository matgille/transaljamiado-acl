import glob
import lxml.etree as ET
import re


import re
from lxml import etree as ET


def year(val):
	"""'1555' ou '1555-03-12' -> 1555 ; absent/invalide -> None."""
	if not val:
		return None
	try:
		return int(val.split("-")[0])
	except ValueError:
		return None


def produced_after(tei, x):
    """True si le texte décrit par ce TEI a été produit après l'année x.

    `tei` : chaîne XML, bytes ou élément lxml. Le type de support n'a pas
    besoin d'être connu a priori : seuls les nœuds suivants sont examinés
    (toute autre date du document est ignorée) :

      - <tei:imprint><tei:date when="1555"/></tei:imprint>          (imprimé)
      - <tei:origin><tei:origDate notBefore-iso="1301" .../></tei:origin>  (manuscrit)

    Les valeurs d'attribut peuvent être une année seule ("1555") ou une
    date ISO complète ("1555-03-12") : seule l'année compte.

    Règle :
      - date certaine (@when) : True si when > x
      - fourchette (@notBefore-iso/@notAfter-iso, repli sans -iso) :
        True seulement si la fourchette est ENTIÈREMENT après x
        (borne inférieure > x) ; à cheval sur x -> False (incertain)
      - aucune date trouvée -> False
    """
    nsmap = {"tei": "http://www.tei-c.org/ns/1.0"}
    date_xpath = ("//tei:imprint/tei:date | "
                  "//tei:origin/tei:origDate")


    for d in tei.xpath(date_xpath, namespaces=nsmap):
        # cas 1 : date certaine (typique de l'imprimé)
        when = year(d.get("when"))
        if when is not None and when > x:
            return True

        # cas 2 : fourchette de datation (typique du manuscrit)
        lo = year(d.get("notBefore-iso") or d.get("notBefore"))
        hi = year(d.get("notAfter-iso") or d.get("notAfter"))
        if lo is not None and hi is not None and lo > x:
            return True

    return False

def import_xml_to_dict(input_dir):
	xml_files = glob.glob(f"{input_dir}/*.xml")
	sentences_pool = []
	for xml_file in xml_files:
		print(f"Treating {xml_file}")
		try:
			as_tree = ET.parse(xml_file)
		except ET.XMLSyntaxError:
			print(f"Syntax error with file {xml_file}. Passing")
			continue

		if not produced_after(as_tree, 1500):
			continue
		xslt_path = "aljamiagen/to_text.xsl"
		xslt = ET.parse(xslt_path)
		transform = ET.XSLT(xslt)
		result = str(transform(as_tree))
		result = re.sub(r"\s+", " ", result)
		split_result = [''] + re.split(r"\.(\s[A-Z&⅋])", result)
		as_sentences = [
			split_result[i - 1] + split_result[i]
			for i in range(1, len(split_result) - 1, 2)
			if i + 1 < len(split_result)
		]
		sentences_pool.extend(as_sentences)
	return sentences_pool
