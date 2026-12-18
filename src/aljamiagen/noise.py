import re
import random

# Normalisation NFKC

def make_rng(seed=None):
	"""Retourne un générateur isolé : jamais l'état global de `random`.
	`seed` peut être un entier (reproductible), un `random.Random` déjà créé
	(partagé entre plusieurs étapes) ou None (non reproductible).
	"""

	return seed if isinstance(seed, random.Random) else random.Random(seed)

def glue_spaces(latin, abjad, proba=0.9, seed=None):
	"""Colle les mots-outils dans l'abjad, par alignement latin/abjad.

	Tant qu'un mot de WORDS est matché (suivi d'un autre token), il est
	collé au token suivant (latin et abjad au même index) et la fonction
	S'APPELLE ELLE-MÊME sur le texte collé ; cas de base : plus aucun mot
	de WORDS n'est matchable.
	Retourne l'abjad avec les espaces supprimés.
	Lève ValueError si latin et abjad n'ont pas le même nombre de tokens.
	"""
	rng = make_rng(seed)
	words = ["de", "en", "contra", "la", "las", "los", "a", "al", "el", "que"]
	latin, abjad = f" {latin} ", f" {abjad} "
	for word in words:
		pattern = re.compile(f" {word} ")
		if re.search(pattern, latin) and rng.random() < proba:
			# Trouver l'index du mot dans latin
			tokens_latin = latin.split()
			tokens_abjad = abjad.split()
			if len(tokens_latin) != len(tokens_abjad):
				return
			space_index = tokens_latin.index(word)
			abjad = " ".join(tokens_abjad[:space_index + 1]) + " ".join(tokens_abjad[space_index + 1:])
			latin = " ".join(tokens_latin[:space_index + 1]) + " ".join(tokens_latin[space_index + 1:])
	return abjad.strip()

def supprimer_vocalises_aleatoire(texte, proba=0.5, seed=None):
	"""
	Supprime aléatoirement les vocalises (harakat) d'un texte arabe.
	proba : probabilité de supprimer chaque vocalise (0.5 = la moitié, 1.0 = toutes)
	seed  : entier ou random.Random, pour rendre le résultat reproductible
	"""
	rng = make_rng(seed)
	return re.sub(
		r"[\u064B-\u065F\u0670]",  # fatha, damma, kasra, sukun, shadda, tanwin, etc.
		lambda m: "" if rng.random() < proba else m.group(),
		texte
	)

def change_segmentation(sentence, seed=None):
	"""
	Randomly introduces spaces (10% probability) and removes 10% of existing spaces in a sentence.

	Args:
		sentence (str): The input sentence to modify
		seed: int or random.Random for reproducible results

	Returns:
		str: The modified sentence with random space changes
	"""
	rng = make_rng(seed)
	# Convert the sentence to a list of characters for easier manipulation
	chars = list(sentence)

	# Step 1: Randomly insert spaces (10% probability for each character)
	i = 0
	while i < len(chars):
		if chars[i] != ' ' and rng.random() < 0.04:  # 10% chance to insert space
			chars.insert(i, ' ')
			i += 1  # Skip the next character to avoid infinite loop
		i += 1

	# Step 2: Identify all space positions
	space_positions = [i for i, char in enumerate(chars) if char == ' ']

	# Step 3: Randomly remove 10% of spaces
	num_spaces_to_remove = max(1, int(len(space_positions) * 0.07))
	spaces_to_remove = rng.sample(space_positions, min(num_spaces_to_remove, len(space_positions)))

	# Remove spaces in reverse order to avoid index shifting issues
	for pos in sorted(spaces_to_remove, reverse=True):
		if pos < len(chars):  # Ensure we don't go out of bounds
			chars.pop(pos)

	# Convert back to string and clean up multiple spaces
	modified_sentence = ' '.join(''.join(chars).split())

	modified_sentence = re.sub(r"\s+", " ", modified_sentence)

	return modified_sentence


def noisify(castillan_original:str, transliterate_fn, seed=None, glue=0.9, harakat=0.06, spacing=True):
	"""
	Bruite un texte castillan, en ajoutant de la segmentation
	:param castillan_original: le texte castillan original
	:param transliterate_fn: la fonction de translittération
	:param seed: entier ou random.Random ; même seed, même bruit (l'état global de `random` n'est jamais touché)
	:param glue: probabilité de coller chaque mot-outil (0.9 ; 0 = jamais) ; harakat: part des voyelles brèves supprimées (0.06) ;
	    spacing: False = pas d'espaces ajoutés/retirés au hasard.  Les valeurs par défaut sont le bruit de l'article (ablation: augment.ablation).
	:return: {"osp": latin, "abj": abjad bruité}, ou None si latin et abjad ne s'alignent pas mot à mot
	"""


	rng = make_rng(seed)  # un seul flux partagé par toutes les étapes

	# On convertit en abjad
	converted_unnoised = transliterate_fn(castillan_original)

	# On applique des règles de segmentation que l'on trouve dans l'abjad (simulation linguistique)
	abjad_segmented = glue_spaces(castillan_original, converted_unnoised, proba=glue, seed=rng)

	if abjad_segmented is None:
		return

	# Drop vocalisation (simulation HTR)
	abjad_vocalisation_bruitee = supprimer_vocalises_aleatoire(abjad_segmented, harakat, rng)


	# Espaces aléatoire (simulation HTR)
	final_noise = change_segmentation(abjad_vocalisation_bruitee, rng) if spacing else abjad_vocalisation_bruitee



	return {"osp": castillan_original, "abj": final_noise}




if __name__ == '__main__':
	from .transliterate import latin_to_abjad
	def test_noisify(latin, abjad):
		# On applique des règles de segmentation que l'on trouve dans l'abjad (simulation linguistique)

		abjad_segmented = glue_spaces(latin, abjad)
		# Drop vocalisation (simulation HTR)
		abjad_vocalisation_bruitee = supprimer_vocalises_aleatoire(abjad_segmented, 0.06)

		# Espaces aléatoire (simulation HTR)
		final_noise = change_segmentation(abjad_vocalisation_bruitee)

		print(f"Original: {latin}")
		print(f"Abjad:  {abjad.replace(' ', '_')}")
		print(f"Noised: {final_noise.replace(' ', '_')}")




	print(noisify("de como el obispo embio a ssu sobrino al rey ptholomeo",
			latin_to_abjad))

