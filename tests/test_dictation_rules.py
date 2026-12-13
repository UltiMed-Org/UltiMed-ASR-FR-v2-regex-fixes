#!/usr/bin/env python3
"""Every rule of rules/dictation_rules.csv must turn its example_pre into its example_post.

Format (inherited from the interhop murmure-regex repo): `id,remplacement,regex,example_pre,
example_post`, `# === section ===` comment lines and blank lines ignored. In `remplacement`,
`$N` is group N and `\\n` a newline (no `\\u`: the apps write it literally). Each rule is
checked on its own example and on EXTRA_CASES, and ids must be unique. Stdlib only: ``python
tests/test_dictation_rules.py`` or pytest.

This file was written by Claude Code.
"""
import csv
import re
from pathlib import Path

CSV = Path(__file__).resolve().parent.parent / "rules" / "dictation_rules.csv"


def load_rules() -> list[dict]:
    lines = [l for l in CSV.read_text().splitlines() if l.strip() and not l.startswith("#")]
    return list(csv.DictReader(lines))


def apply(rule: dict, text: str) -> str:
    """Apply one rule like the apps do: $N groups, \\n newline."""
    repl = re.sub(r"\$(\d+)", r"\\g<\1>", rule["remplacement"].replace("\\n", "\n"))
    pattern, flags = rule["regex"], 0
    if pattern.startswith("(?i)"):
        pattern, flags = pattern[4:], re.IGNORECASE
    return re.sub(pattern, repl, text, flags=flags)


# Extra (input, expected) cases per rule id, beyond the CSV's own example.
EXTRA_CASES = {
    # Acronyms of French psychiatric care (HAV, SPDT, SPPI, SPDRE, SDRE) always in capitals.
    "ccf1580d-7f34": [
        ("Hav libre", "HAV libre"), ("H.A.V", "HAV"), ("au Havre", "au Havre"), ("une hava", "une hava"),
    ],
    "515dd3cf-3a38": [("Spdt", "SPDT"), ("S.P.D.T.", "SPDT."), ("en spdre", "en spdre")],
    "9169657a-9e38": [("Sppi", "SPPI"), ("SP PI", "SPPI")],
    "10c5184e-5150": [("Spdre", "SPDRE"), ("S.P.D.R.E", "SPDRE"), ("SPD RE", "SPDRE")],
    "9695e38a-5406": [("Sdre levée", "SDRE levée"), ("SD RE", "SDRE"), ("en spdre", "en spdre")],
    "fffca02a-719c": [
        ("pouls soixante-quinze régulier", "FC soixante-quinze bpm régulier"),
        ("pouls soixante et onze", "FC soixante et onze bpm"),
        ("pouls un peu filant", "pouls un peu filant"),
        # pou, poux, poul: mishearings of pouls before a number
        ("pou soixante-quinze", "FC soixante-quinze bpm"),
        ("poux 80 régulier", "FC 80 bpm régulier"),
        ("poul 75", "FC 75 bpm"),
        ("des poux chez l'enfant", "des poux chez l'enfant"),
    ],
    "06d75c31-d1ec": [("saturation quatre-vingt-dix-huit", "SpO2 quatre-vingt-dix-huit%")],
    "ed823169-bf6c": [
        ("tension cent vingt quatre-vingts", "TA : cent vingt/quatre-vingts"),
        ("tension cent trente quatre vingt", "TA : cent trente/quatre vingt"),
        ("tension cent quarante quatre-vingt-dix", "TA : cent quarante/quatre-vingt-dix"),
        ("tension douze huit", "tension douze huit"),
    ],
    "c2014990-6290": [
        ("température trente-huit deux", "T° trente-huit,deux"),
        ("température trente-huit virgule deux", "T° trente-huit,deux"),
        ("température 38 virgule 2", "T° 38,2"),
        ("température trente-sept", "température trente-sept"),
    ],
    "192c715c-d03c": [
        ("quinze milligrammes par kilo par jour", "quinze mg/kg/j"),
        ("15 milligramme par kilo par jour", "15 mg/kg/j"),
    ],
    "b8cf1d1d-1380": [("a retour à la ligne : b", "a\nb")],
    "7516e9dc-ea5e": [("a saute une ligne: b", "a\nb"), ("a sous du ligne b", "a\nb")],
    "a6f92682-8234": [
        ("a saut de ligne : b", "a\n\nb"),
        ("a sots de lignes b", "a\n\nb"),
        ("a sauts de lignes. b", "a\n\nb"),
        ("a sous d'une ligne b", "a\n\nb"),
    ],
    # "paragraphe suivant" ends the sentence and leaves a blank line (the app capitalizes the next line)
    "fa70465d-0cc8": [
        ("a paragraphe suivant b", "a.\n\nb"),
        ("a. Paragraphe suivant. b", "a.\n\nb"),
        ("a, paragraphes suivants : b", "a.\n\nb"),
        ("voir le paragraphe suivant", "voir le paragraphe suivant"),
        ("dans les paragraphes suivants", "dans les paragraphes suivants"),
        ("au paragraphe suivant", "au paragraphe suivant"),
        ("le paragraphe suivante", "le paragraphe suivante"),
    ],
    "4fa12e22-330d": [
        ("Un mg le soir", "1 mg le soir"),
        ("une UI, un µg", "1 UI, 1 µg"),
        ("un gramme, un génie", "un gramme, un génie"),
    ],
    "b60760a1-eba9": [("a trois points de suture", "a trois points de suture")],
    "5303b21e-9899": [("il dit : ... ", "il dit... "), ("a:...b", "a...b")],
    "cf6dd67c-cc34": [("la pointe du coeur", "la pointe du coeur"), ("trois points de suture", "trois points de suture"), ("a point. b", "a. b")],
    "e4b20116-c9cb": [
        ("anti trade union inflammatoire", "anti-inflammatoire"),
        ("anti très union inflammatoire", "anti-inflammatoire"),
        ("anti trait d’union inflammatoire", "anti-inflammatoire"),
    ],
    "bdb72b0f-f2b0": [
        ("j'ai mal ferré les guillemets depuis", "j'ai mal\" depuis"),
        ("j'ai mal fermer les guillemets depuis", "j'ai mal\" depuis"),
    ],
    "c5b833e4-f4a0": [("a viagule b", "a, b")],
    "aed2fe98-5b8d": [
        ("Attention trois points d'exclamation", "Attention !!! "),
        ("Attention 3 points d’exclamation.", "Attention !!! "),
        ("on compte 13 points d'exclamation", "on compte 13 points d'exclamation"),
    ],
    "80602648-e022": [("ouvait la parenthèse", "("), ("Ouvez la parenthèse", "(")],
    "f5b91b4a-5aad": [("a nouveau-tiret : b", "a- b"), ("a nouveaux tirets. b", "a- b"), ("a nouveau tirai b", "a- b")],
    "3f1c9a2e-7b4d": [("a nouvel alinéa : b", "a    b"), ("x alignéa. y", "x    y")],
    # "de points" heard instead of "deux points" (UltiMed v1/v2): only after a word that
    # cannot be followed by a real "de points" quantity, and not before a word that
    # makes it one. Exclusions mined on medical texts, real stitch contexts and web text.
    "220ff472-4915": [
        ("Conclusion de points RAS", "Conclusion : RAS"),
        ("Au total de points une pneumopathie.", "Au total : une pneumopathie."),
        ("Traitement. De points, paracétamol 1 g.", "Traitement : paracétamol 1 g."),
        ("pas de point d'appel infectieux", "pas de point d'appel infectieux"),
        ("pas de points de suture", "pas de points de suture"),
        ("date de point", "date de point"),
        ("stéréogramme de points aléatoires", "stéréogramme de points aléatoires"),
        ("bouffées de pointes-ondes", "bouffées de pointes-ondes"),
        ("un nuage de points", "un nuage de points"),
        ("son total de points à 24", "son total de points à 24"),
        ("Fermeture par de points séparés", "Fermeture par de points séparés"),
        ("suture par de points en X", "suture par de points en X"),
        ("beaucoup de points communs", "beaucoup de points communs"),
        ("De points RAS", "De points RAS"),  # no word before it
    ],
    # A dictated "point" is a period, but not the noun: after an article or a preposition,
    # or before a word that completes it. Exclusions mined on medical texts and web text.
    "cf6dd67c-cc34": [
        ("Apyrétique point Le patient va bien", "Apyrétique. Le patient va bien"),
        ("point", ". "),
        ("TA 12/8 point Suite", "TA 12/8. Suite"),
        ("Examen normal, point. Le patient", "Examen normal. Le patient"),
        ("pas de point d'appel infectieux", "pas de point d'appel infectieux"),
        ("point de côté droit", "point de côté droit"),
        ("mise au point du traitement", "mise au point du traitement"),
        ("le point de vue du patient", "le point de vue du patient"),
        ("à quel point il souffre", "à quel point il souffre"),
        ("coup de point au visage", "coup de point au visage"),
        ("un point noir", "un point noir"),
        ("sur ce point", "sur ce point"),
        ("point par point", "point par point"),
        ("Fermeture par point séparé", "Fermeture par point séparé"),
        ("faire le point avec la famille", "faire le point avec la famille"),
        ("faire un point", "faire un point"),
        ("faire des points", "faire des points"),
        ("faire les points", "faire les points"),
        ("faire un nouveau point", "faire un nouveau point"),
        ("faire un autre point", "faire un autre point"),
        ("un petit point rapide", "un petit point rapide"),
        ("un rapide point", "un rapide point"),
        ("faire un vrai point", "faire un vrai point"),
        ("un bref point", "un bref point"),
        ("le second point", "le second point"),
        ("le deuxième point", "le deuxième point"),
        ("Patient calme point Repart", "Patient calme. Repart"),
    ],
}


def test_no_uppercase_escape() -> None:
    """Apps do not support \\u and print it (seen: "- \\ubonjour")."""
    bad = [r["id"] for r in load_rules() if "\\u" in r["remplacement"]]
    assert not bad, bad


def test_no_group_glued_to_a_name_char() -> None:
    """Rust's regex reads "$1h" as the group named "1h" (empty): put the suffix in a group."""
    bad = [r["id"] for r in load_rules() if re.search(r"\$\d+[A-Za-z_]", r["remplacement"])]
    assert not bad, bad


def test_extra_cases() -> None:
    rules = {r["id"]: r for r in load_rules()}
    bad = [(i, pre, post, apply(rules[i], pre)) for i, cases in EXTRA_CASES.items()
           for pre, post in cases if apply(rules[i], pre) != post]
    assert not bad, "\n".join(map(repr, bad))


def test_examples() -> None:
    rules = load_rules()
    assert rules, "no rules loaded"
    bad = []
    for r in rules:
        expected = r["example_post"].replace("\\n", "\n")
        got = apply(r, r["example_pre"])
        if got != expected:
            bad.append((r["id"], r["example_pre"], expected, got))
    assert not bad, "\n".join(map(repr, bad))


def test_unique_ids() -> None:
    ids = [r["id"] for r in load_rules()]
    assert len(ids) == len(set(ids)), "duplicate ids"



# Rules writing a temporary form that a later rule undoes on purpose, so their
# own example never survives the whole list: "à la ligne de base" becomes
# "à la-ligne de base" to hide it from the line break rule, then goes back.
# IN_ORDER_CASES checks them instead.
# Same for "9 h 5" -> "9h 05" (a literal 0 cannot follow a group portably), glued by the next rule.
TEMPORARY_FORM_RULES = {
    "7b0cbb3c-9ef7", "3a464cb9-02b5",
    # "1h et demie" -> "1h 30", "2 h et quart" -> "2h 15", "8h pile" -> "8h 00", glued like "17 h 10".
    "a94ff9da-b203", "8f2ff7a5-bdb4", "1e2aa3ae-0cff",
}


def test_rules_do_not_interfere() -> None:
    """All rules applied in file order still give each rule's own example
    (as apps run them): no rule undoes another one's work."""
    rules = load_rules()
    bad = []
    for r in rules:
        if r["id"] in TEMPORARY_FORM_RULES:
            continue
        text = r["example_pre"]
        for other in rules:
            text = apply(other, text)
        if text != r["example_post"].replace("\\n", "\n"):
            bad.append((r["id"], r["example_pre"], text))
    assert not bad, "\n".join(map(repr, bad))

# Whole sentences through all the rules in file order, for rules that
# compete for the same words ("deux points" is also the colon command).
IN_ORDER_CASES = [
    ("Attention deux points d'exclamation", "Attention deux ! "),
    ("Vraiment deux points d'interrogation", "Vraiment deux ? "),
    ("Attention trois points d'exclamation", "Attention !!! "),
    ("Traitement deux points paracétamol", "Traitement : paracétamol"),
    # A colon the model already wrote next to "deux points" is absorbed, not doubled.
    ("Examen : deux points normal", "Examen : normal"),
    ("Examen deux points : normal", "Examen : normal"),
    ("Examen: deux points normal", "Examen : normal"),
    # Hours after a number become "h", per night/day/week becomes /nuit, /j, /sem.
    ("dort une heure par nuit", "dort 1h/nuit"),
    ("Une heure après la prise", "1h après la prise"),
    ("sommeil de six heures par nuit", "sommeil de six h/nuit"),
    ("marche deux heures par jour", "marche deux h/j"),
    ("sport 3 heures par semaine", "sport 3h/sem"),
    ("dort 1h par nuit", "dort 1h/nuit"),
    ("surveillance vingt-quatre heures sur vingt-quatre", "surveillance vingt-quatre h sur vingt-quatre"),
    ("à dix-huit heures", "à dix-huit h"),
    ("pendant 1,5 heure", "pendant 1,5h"),
    ("se lève 3 fois par nuit", "se lève 3/nuit"),
    ("se lève trois fois par nuit", "se lève trois/nuit"),
    ("se lève une fois par nuit", "se lève 1/nuit"),
    ("Une fois par jour le matin", "1/j le matin"),
    ("prend une fois par semaine", "prend 1/sem"),
    ("une fois par hasard", "une fois par hasard"),
    ("paracétamol 3 fois par jour", "paracétamol 3/j"),
    # "X sur Y" between two numbers becomes "X/Y"; only the separator changes.
    ("EVA cinq sur dix", "EVA cinq/dix"),
    ("MMSE vingt-cinq sur trente", "MMSE vingt-cinq/trente"),
    ("Glasgow 15 sur 15", "Glasgow 15/15"),
    ("EVA 7,5 sur 10", "EVA 7,5/10"),
    ("Cinq sur dix au repos", "Cinq/dix au repos"),
    ("allongé deux jours sur trois", "allongé deux jours sur trois"),
    ("pose deux sur la table", "pose deux sur la table"),
    # Days after surgery or admission: "J 5" -> "J5" (digits only, capital J).
    ("ablation des fils à J 10", "ablation des fils à J10"),
    ("revu à J 0 et J 7", "revu à J0 et J7"),
    ("3/j 5 jours", "3/j 5 jours"),
    # No number before "heure": untouched.
    ("revu tout à l'heure", "revu tout à l'heure"),
    ("réveil de bonne heure", "réveil de bonne heure"),
    ("pendant plus d'une heure", "pendant plus d'une heure"),
    ("à l'heure actuelle", "à l'heure actuelle"),
    ("toutes les heures", "toutes les heures"),
    ("des heures par jour", "des heures par jour"),
    # Per month after a number or hours.
    ("crises 3 par mois", "crises 3/mois"),
    ("migraines 2 heures par mois", "migraines 2h/mois"),
    ("dort 1h par mois", "dort 1h/mois"),
    ("le premier par mois", "le premier par mois"),
    # "à la ligne" before "isoélectrique" or "de base" is a line, not a line break.
    ("retour à la ligne de base", "retour à la ligne de base"),
    ("sus-décalage par rapport à la ligne isoélectrique", "sus-décalage par rapport à la ligne isoélectrique"),
    ("Retour à la ligne iso-électrique", "Retour à la ligne iso-électrique"),
    ("texte à la ligne suite", "texte\nsuite"),
    # A lone "Di" is "Dit"; DiGeorge is written in one word by manual_fix_rules first.
    ("Di venir de Paris", "Dit venir de Paris"),
    ("syndrome de DiGeorge", "syndrome de DiGeorge"),
    ("auto- ou hétéroagressivité", "auto ou hétéroagressivité"),
    ("Auto- et hétéro-agressif", "Auto et hétéro-agressif"),
    ("auto-agressif", "auto-agressif"),
    # A digit before "h" is glued, minutes after hours too; minutes become "min"
    # ("Nmin" once the numbers are digits) and "un an" becomes "1 an".
    ("à 17 h 10", "à 17h10"),
    ("à 17h 10", "à 17h10"),
    ("pendant 2 h 30 minutes", "pendant 2h30"),
    ("à 9 h", "à 9h"),
    ("à 9 h 5", "à 9h05"),
    ("depuis vingt et une minutes", "depuis vingt et une minutes"),  # text2num gives "21 minutes" first in Plumed
    ("depuis 40 minutes", "depuis 40min"),
    ("depuis quarante minutes", "depuis quarante min"),
    ("une minute plus tard", "1min plus tard"),
    ("il y a quelques minutes", "il y a quelques minutes"),
    ("battements par minute", "bpm"),
    ("arrivé à 1h et demie", "arrivé à 1h30"),
    ("arrivé à 1 h et demi", "arrivé à 1h30"),
    ("à 14 h et quart", "à 14h15"),
    ("à 8h pile", "à 8h00"),
    ("à 8 h pille", "à 8h00"),
    ("une pile de dossiers", "une pile de dossiers"),
    ("deux et demie", "deux et demie"),
    ("hospitalisé il y a un an", "hospitalisé il y a 1 an"),
    ("Un an plus tard", "1 an plus tard"),
    ("un ananas", "un ananas"),
    # The "deux points" rule runs first, so both spellings give one colon.
    ("Conclusion de points deux points RAS", "Conclusion : RAS"),
    ("Antécédents de points : HTA", "Antécédents : HTA"),
]


def test_in_order_cases() -> None:
    rules = load_rules()
    bad = []
    for pre, post in IN_ORDER_CASES:
        text = pre
        for rule in rules:
            text = apply(rule, text)
        if text != post:
            bad.append((pre, post, text))
    assert not bad, "\n".join(map(repr, bad))


if __name__ == "__main__":
    test_examples()
    test_unique_ids()
    test_no_uppercase_escape()
    test_no_group_glued_to_a_name_char()
    test_rules_do_not_interfere()
    test_in_order_cases()
    test_extra_cases()
    print(f"{len(load_rules())} dictation rules ok")
