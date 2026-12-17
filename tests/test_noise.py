import random
import re
import unittest

import _path  # noqa: F401

from aljamiagen.noise import (change_segmentation, glue_spaces, noisify,
                               supprimer_vocalises_aleatoire)
from aljamiagen.transliterate import latin_to_abjad

HARAKAT = re.compile("[\u064B-\u065F\u0670]")


class TestGlueSpaces(unittest.TestCase):
    def test_colle_un_mot_outil(self):
        self.assertEqual(glue_spaces("de como bispo", "D K B", proba=1.0), "DK B")

    def test_colle_les_mots_outils_succcessifs(self):
        # "de" est collé à "como", puis "el" (aussi un mot-outil) est collé à "obispo"
        self.assertEqual(glue_spaces("de como el obispo", "D K E O", proba=1.0), "DK EO")

    def test_colle_a_el(self):
        # "a" est collé à "el" ; "el" n'est plus matchable ensuite (plus d'espace avant)
        result = glue_spaces("a el rey", "A E R", proba=1.0)
        self.assertEqual(result, "AE R")

    def test_aucun_mot_outil(self):
        self.assertEqual(glue_spaces("como siempre", "K S", proba=1.0), "K S")

    def test_resultat_strippe(self):
        result = glue_spaces("de como", "D C", proba=1.0)
        self.assertEqual(result, result.strip())
        self.assertEqual(result, "DC")

    def test_taille_differente_renvoie_none(self):
        # latin et abjad ne s'alignent pas mot à mot : None (noisify le propage, generate.py saute la ligne)
        self.assertIsNone(glue_spaces("de como el", "D K", proba=1.0))

    def test_proba_par_defaut(self):
        from inspect import signature
        self.assertEqual(signature(glue_spaces).parameters["proba"].default, 0.9)

    def test_proba_0_ne_colle_rien(self):
        self.assertEqual(glue_spaces("de como el obispo", "D K E O", proba=0.0), "D K E O")

    def test_seed_reproductible(self):
        args = ("de como el obispo a el rey", "D K E O A E R")
        self.assertEqual(glue_spaces(*args, proba=0.5, seed=3),
                         glue_spaces(*args, proba=0.5, seed=3))

    def test_proba_intermediaire_varie_selon_la_seed(self):
        args = ("de como el obispo a el rey", "D K E O A E R")
        outs = {glue_spaces(*args, proba=0.5, seed=k) for k in range(30)}
        self.assertGreater(len(outs), 1)


class TestSupprimerVocalises(unittest.TestCase):
    def test_proba_1_supprime_toutes_les_vocalises(self):
        texte = "كَتَبَ"  # kataba avec harakat
        self.assertEqual(supprimer_vocalises_aleatoire(texte, proba=1.0), "كتب")

    def test_proba_0_garde_tout(self):
        texte = "كَتَبَ"
        self.assertEqual(supprimer_vocalises_aleatoire(texte, proba=0.0), texte)

    def test_seed_reproductible(self):
        texte = "مُدَرِّسَةٌ"
        a = supprimer_vocalises_aleatoire(texte, proba=0.5, seed=42)
        b = supprimer_vocalises_aleatoire(texte, proba=0.5, seed=42)
        self.assertEqual(a, b)

    def test_sans_vocalises_inchange(self):
        texte = "hello world"
        self.assertEqual(supprimer_vocalises_aleatoire(texte, proba=1.0), texte)

    def test_proba_1_ne_laisse_aucune_harakat(self):
        texte = "بِ wondersland مُدَرِّسَةٌ"
        out = supprimer_vocalises_aleatoire(texte, proba=1.0)
        self.assertIsNone(HARAKAT.search(out))


class TestChangeSegmentation(unittest.TestCase):
    def test_pas_d_espaces_doubles(self):
        out = change_segmentation("le chat dort sur la chaise", seed=1)
        self.assertNotIn("  ", out)

    def test_seed_reproductible(self):
        a = change_segmentation("le chat dort sur la chaise", seed=7)
        b = change_segmentation("le chat dort sur la chaise", seed=7)
        self.assertEqual(a, b)

    def test_seeds_differentes_donnent_des_sorties_differentes(self):
        s = "le chat dort sur la chaise rouge et le chien aboie dans la cour"
        outs = {change_segmentation(s, seed=k) for k in range(20)}
        self.assertGreater(len(outs), 1)

    def test_longueur_raisonnable(self):
        s = "le chat dort sur la chaise rouge"
        out = change_segmentation(s, seed=3)
        self.assertGreater(len(out), 0)
        self.assertLess(abs(len(out) - len(s)), len(s))

    def test_chaine_vide(self):
        self.assertEqual(change_segmentation(""), "")


class TestReproductibilite(unittest.TestCase):
    TEXT = "de como el obispo embio a ssu sobrino al rey ptholomeo"

    def test_noisify_meme_seed_meme_sortie(self):
        a = noisify(self.TEXT, latin_to_abjad, seed=11)
        b = noisify(self.TEXT, latin_to_abjad, seed=11)
        self.assertEqual(a, b)

    def test_noisify_garde_le_latin(self):
        out = noisify(self.TEXT, latin_to_abjad, seed=5)
        self.assertEqual(out["osp"], self.TEXT)
        self.assertIsInstance(out["abj"], str)

    def test_noisify_non_alignable_renvoie_none(self):
        self.assertIsNone(noisify("de como el", lambda latin: "D K", seed=1))

    def test_noisify_seeds_differentes(self):
        outs = {noisify(self.TEXT, latin_to_abjad, seed=k)["abj"] for k in range(20)}
        self.assertGreater(len(outs), 1)

    def test_etat_global_intact(self):
        random.seed(123)
        expected = random.random()
        random.seed(123)
        noisify(self.TEXT, latin_to_abjad, seed=1)
        supprimer_vocalises_aleatoire("كَتَبَ", 0.5, seed=2)
        change_segmentation("le chat dort", seed=3)
        self.assertEqual(random.random(), expected)

    def test_rng_partage_avance(self):
        rng = random.Random(4)
        first = change_segmentation(self.TEXT, seed=rng)
        second = change_segmentation(self.TEXT, seed=rng)
        rng = random.Random(4)
        self.assertEqual(first, change_segmentation(self.TEXT, seed=rng))
        self.assertEqual(second, change_segmentation(self.TEXT, seed=rng))


if __name__ == "__main__":
    unittest.main()