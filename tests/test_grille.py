import random

import pytest

from motsfleches.grille import Fleche, Mot, generer_grille, suites, valider


@pytest.mark.parametrize("lignes, colonnes", [(5, 5), (8, 8), (10, 13), (14, 11), (15, 12)])
@pytest.mark.parametrize("graine", range(4))
def test_grille_generee_est_valide(lexique, lignes, colonnes, graine):
    grille = generer_grille(lignes, colonnes, lexique, random.Random(graine))
    assert valider(grille) == []
    assert (len(grille.solution), len(grille.solution[0])) == (lignes, colonnes)


def test_mots_et_definitions_viennent_du_csv(lexique, definitions):
    connues = {(d.texte, d.reponse) for d in definitions}
    grille = generer_grille(12, 10, lexique, random.Random(0))
    assert all((m.definition.texte, m.definition.reponse) in connues for m in grille.mots)


def test_les_quatre_types_de_fleches_apparaissent(lexique):
    grille = generer_grille(12, 10, lexique, random.Random(0))
    assert {m.fleche for m in grille.mots} == set(Fleche)


def test_suites_ignore_les_lettres_isolees():
    noires = [[True, False, True], [False, False, False]]
    assert suites(noires) == [((1, 0), (1, 1), (1, 2)), ((0, 1), (1, 1))]


def test_validation_detecte_une_lettre_modifiee(lexique):
    grille = generer_grille(10, 9, lexique, random.Random(1))
    l, c = grille.mots[0].cases[0]
    grille.solution[l][c] = "Z" if grille.solution[l][c] != "Z" else "A"
    assert valider(grille)


def test_validation_detecte_un_mot_sans_definition(lexique):
    grille = generer_grille(10, 9, lexique, random.Random(1))
    grille.mots.pop()
    assert valider(grille)


def test_validation_detecte_une_mauvaise_fleche(lexique):
    grille = generer_grille(10, 9, lexique, random.Random(1))
    m = grille.mots[0]
    autre = next(f for f in Fleche if f.sortie != m.fleche.sortie and f.lecture == m.fleche.lecture)
    grille.mots[0] = Mot(m.definition, autre, m.case_definition, m.cases)
    assert valider(grille)


def test_la_reponse_na_est_conservee(definitions):
    assert any(d.reponse == "NA" for d in definitions)
