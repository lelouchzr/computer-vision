"""Construction et validation de grilles de mots fléchés."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum

from .donnees import Definition

Case = tuple[int, int]
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Fleche(str, Enum):
    """Trajet de la flèche : sortie de la case définition, puis sens de lecture du mot."""

    DROITE = "droite"
    BAS = "bas"
    DROITE_BAS = "droite_bas"  # coudée : sort à droite, le mot se lit vers le bas
    BAS_DROITE = "bas_droite"  # coudée : sort en bas, le mot se lit vers la droite

    @property
    def sortie(self) -> Case:
        return (0, 1) if self in (Fleche.DROITE, Fleche.DROITE_BAS) else (1, 0)

    @property
    def lecture(self) -> Case:
        return (0, 1) if self in (Fleche.DROITE, Fleche.BAS_DROITE) else (1, 0)

    @property
    def coudee(self) -> bool:
        return self in (Fleche.DROITE_BAS, Fleche.BAS_DROITE)


@dataclass(frozen=True)
class Mot:
    definition: Definition
    fleche: Fleche
    case_definition: Case
    cases: tuple[Case, ...]


@dataclass
class Grille:
    lignes: int
    colonnes: int
    solution: list[list[str | None]]  # None pour une case définition
    mots: list[Mot] = field(default_factory=list)

    def mots_par_case(self) -> dict[Case, list[Mot]]:
        """Mots de chaque case définition, celui qui sort à droite en premier (en haut)."""
        groupes: dict[Case, list[Mot]] = defaultdict(list)
        for mot in self.mots:
            groupes[mot.case_definition].append(mot)
        for groupe in groupes.values():
            groupe.sort(key=lambda m: (m.fleche.sortie[0], m.fleche.coudee))
        return dict(groupes)


class GrilleImpossible(RuntimeError):
    """Aucune grille trouvée dans la limite d'essais."""


# --------------------------------------------------------------------------- lexique


class Lexique:
    """Index des réponses par longueur et par lettre, sous forme de champs de bits."""

    def __init__(self, definitions: list[Definition], prioritaires: set[str] = frozenset()):
        self.definitions: dict[str, list[Definition]] = defaultdict(list)
        for d in definitions:
            self.definitions[d.reponse].append(d)
        par_longueur: dict[int, list[str]] = defaultdict(list)
        for reponse in sorted(self.definitions):
            par_longueur[len(reponse)].append(reponse)
        self.mots = dict(par_longueur)
        self.index = {n: {m: i for i, m in enumerate(ms)} for n, ms in self.mots.items()}
        self.masques: dict[int, list[dict[str, int]]] = {}
        self.prioritaires: dict[int, int] = {}
        for n, mots in self.mots.items():
            masques = [dict.fromkeys(ALPHABET, 0) for _ in range(n)]
            prioritaire = 0
            for i, mot in enumerate(mots):
                bit = 1 << i
                for position, lettre in enumerate(mot):
                    masques[position][lettre] |= bit
                if mot in prioritaires:
                    prioritaire |= bit
            self.masques[n] = masques
            self.prioritaires[n] = prioritaire

    def tous(self, longueur: int) -> int:
        return (1 << len(self.mots.get(longueur, ()))) - 1


# --------------------------------------------------------------------------- gabarit


def suites(noires: list[list[bool]]) -> list[tuple[Case, ...]]:
    """Toutes les suites de 2 cases lettres ou plus, horizontales puis verticales."""
    lignes, colonnes = len(noires), len(noires[0])
    trouvees = []
    axes = [[(l, c) for c in range(colonnes)] for l in range(lignes)]
    axes += [[(l, c) for l in range(lignes)] for c in range(colonnes)]
    for axe in axes:
        courante: list[Case] = []
        for l, c in axe:
            if noires[l][c]:
                if len(courante) >= 2:
                    trouvees.append(tuple(courante))
                courante = []
            else:
                courante.append((l, c))
        if len(courante) >= 2:
            trouvees.append(tuple(courante))
    return trouvees


def _fleches_possibles(suite: tuple[Case, ...], noires: list[list[bool]]) -> list[tuple[Case, Fleche]]:
    l, c = suite[0]
    horizontale = suite[1][0] == l
    options = []
    if c > 0 and noires[l][c - 1]:
        options.append(((l, c - 1), Fleche.DROITE if horizontale else Fleche.DROITE_BAS))
    if l > 0 and noires[l - 1][c]:
        options.append(((l - 1, c), Fleche.BAS_DROITE if horizontale else Fleche.BAS))
    # La flèche directe est l'option par défaut.
    options.sort(key=lambda o: o[1].coudee)
    return options


def _affecter(noires: list[list[bool]], alea: random.Random | None = None):
    """Associe chaque suite à une case définition (1 à 2 par case), ou None si impossible."""
    charge: dict[Case, int] = {
        (l, c): 0 for l, rang in enumerate(noires) for c, n in enumerate(rang) if n
    }
    affectation = []
    for suite in suites(noires):
        options = _fleches_possibles(suite, noires)
        if not options:
            return None
        affectation.append((suite, options, options[0]))
        charge[options[0][0]] += 1
    if any(not 1 <= n <= 2 for n in charge.values()):
        return None
    if alea is not None:
        for i, (suite, options, choix) in enumerate(affectation):
            if len(options) == 2 and alea.random() < 0.35:
                autre = options[1]
                if charge[choix[0]] == 2 and charge[autre[0]] == 1:
                    charge[choix[0]] -= 1
                    charge[autre[0]] += 1
                    affectation[i] = (suite, options, autre)
    return [(suite, choix) for suite, _, choix in affectation]


def creer_gabarit(lignes: int, colonnes: int, alea: random.Random) -> list[list[bool]] | None:
    """Place les cases définition : bords alternés, puis cases intérieures pour couper les mots."""
    noires = [[(l == 0 and c % 2 == 0) or (c == 0 and l % 2 == 0) for c in range(colonnes)] for l in range(lignes)]
    longueur_max = alea.choice([6, 7, 7, 8])
    densite = alea.uniform(0.20, 0.25)
    interieur = [(l, c) for l in range(1, lignes) for c in range(1, colonnes)]

    def acceptable(l: int, c: int) -> bool:
        noires[l][c] = True
        trouvees = suites(noires)
        couvertes = {case for s in trouvees for case in s}
        valide = (
            _affecter(noires) is not None
            and all(noires[i][j] or (i, j) in couvertes for i in range(lignes) for j in range(colonnes))
            and sum(len(s) == 2 for s in trouvees) <= max(2, len(trouvees) // 7)
        )
        noires[l][c] = False
        return valide

    for _ in range(lignes * colonnes):
        longues = [s for s in suites(noires) if len(s) > longueur_max]
        total = sum(map(sum, noires))
        if longues:
            suite = max(longues, key=len)
            candidates = [k for k in suite if k[0] > 0 and k[1] > 0]
        elif total < densite * lignes * colonnes:
            candidates = [k for k in interieur if not noires[k[0]][k[1]]]
        else:
            return noires
        alea.shuffle(candidates)
        choix = next((k for k in candidates if acceptable(*k)), None)
        if choix is None:
            return None if longues else noires
        noires[choix[0]][choix[1]] = True
    return None


# --------------------------------------------------------------------------- remplissage


class _Remplissage:
    """Remplit un gabarit par recherche avec retour arrière et propagation des contraintes."""

    def __init__(self, emplacements: list[tuple[Case, ...]], lexique: Lexique, alea: random.Random, budget: int):
        self.emplacements = emplacements
        self.lexique = lexique
        self.alea = alea
        self.budget = budget
        occupants: dict[Case, list[tuple[int, int]]] = defaultdict(list)
        for i, cases in enumerate(emplacements):
            for position, case in enumerate(cases):
                occupants[case].append((i, position))
        # croisements[i] = [(position dans i, autre emplacement, position dans l'autre)]
        self.croisements: list[list[tuple[int, int, int]]] = [[] for _ in emplacements]
        for paire in occupants.values():
            if len(paire) == 2:
                (a, pa), (b, pb) = paire
                self.croisements[a].append((pa, b, pb))
                self.croisements[b].append((pb, a, pa))

    def resoudre(self) -> list[str] | None:
        domaines = [self.lexique.tous(len(e)) for e in self.emplacements]
        if not self._propager(domaines, list(range(len(domaines)))):
            return None
        return self._chercher(domaines, frozenset())

    def _propager(self, domaines: list[int], a_traiter: list[int]) -> bool:
        while a_traiter:
            i = a_traiter.pop()
            domaine = domaines[i]
            if not domaine:
                return False
            masques = self.lexique.masques[len(self.emplacements[i])]
            for position, j, position_j in self.croisements[i]:
                masques_j = self.lexique.masques[len(self.emplacements[j])][position_j]
                permis = 0
                for lettre, masque in masques[position].items():
                    if domaine & masque:
                        permis |= masques_j[lettre]
                nouveau = domaines[j] & permis
                if nouveau != domaines[j]:
                    if not nouveau:
                        return False
                    domaines[j] = nouveau
                    if j not in a_traiter:
                        a_traiter.append(j)
        return True

    def _tirer(self, domaine: int, nombre: int) -> list[int]:
        """Tire au plus `nombre` indices distincts dans le domaine."""
        tires = []
        while domaine and len(tires) < nombre:
            decale = domaine >> self.alea.randrange(domaine.bit_length())
            bas = decale & -decale
            i = domaine.bit_length() - decale.bit_length() + bas.bit_length() - 1
            tires.append(i)
            domaine &= ~(1 << i)
        return tires

    def _chercher(self, domaines: list[int], places: frozenset[int]) -> list[str] | None:
        if len(places) == len(domaines):
            return [self.lexique.mots[len(e)][d.bit_length() - 1] for e, d in zip(self.emplacements, domaines)]
        self.budget -= 1
        if self.budget < 0:
            return None
        i = min((k for k in range(len(domaines)) if k not in places), key=lambda k: (domaines[k].bit_count(), k))
        longueur = len(self.emplacements[i])
        prioritaire = domaines[i] & self.lexique.prioritaires[longueur]
        candidats = self._tirer(prioritaire, 6) + self._tirer(domaines[i] & ~prioritaire, 14)

        def souplesse(indice: int) -> float:
            """Plus petit nombre de mots encore possibles sur les croisements."""
            mot = self.lexique.mots[longueur][indice]
            restes = [
                (domaines[j] & self.lexique.masques[len(self.emplacements[j])][pj][mot[p]]).bit_count()
                for p, j, pj in self.croisements[i]
                if j not in places
            ]
            bonus = 3.0 if prioritaire >> indice & 1 else 1.0
            return bonus * min(restes, default=1)

        candidats.sort(key=souplesse, reverse=True)
        for indice in candidats[:8]:
            suite = list(domaines)
            suite[i] = 1 << indice
            modifies = [i]
            # Un même mot ne figure qu'une fois dans la grille.
            for k, emplacement in enumerate(self.emplacements):
                if k != i and len(emplacement) == longueur and suite[k] >> indice & 1:
                    suite[k] &= ~(1 << indice)
                    modifies.append(k)
            if self._propager(suite, modifies):
                resultat = self._chercher(suite, places | {i})
                if resultat is not None:
                    return resultat
            if self.budget < 0:
                return None
        return None


def generer_grille(
    lignes: int, colonnes: int, lexique: Lexique, alea: random.Random, essais: int = 400, budget: int = 150
) -> Grille:
    """Génère une grille valide. Les limites comptent des nœuds, pas du temps, pour rester reproductible."""
    if lignes < 5 or colonnes < 5:
        raise ValueError("Une grille doit compter au moins 5 lignes et 5 colonnes.")
    for _ in range(essais):
        noires = creer_gabarit(lignes, colonnes, alea)
        affectation = noires and _affecter(noires, alea)
        if not affectation:
            continue
        reponses = _Remplissage([s for s, _ in affectation], lexique, alea, budget).resoudre()
        if reponses is None or len(set(reponses)) != len(reponses):
            continue
        return _assembler(noires, affectation, reponses, lexique, alea)
    raise GrilleImpossible(f"Pas de grille {lignes}x{colonnes} après {essais} essais.")


def _assembler(noires, affectation, reponses, lexique: Lexique, alea: random.Random) -> Grille:
    lignes, colonnes = len(noires), len(noires[0])
    solution: list[list[str | None]] = [[None] * colonnes for _ in range(lignes)]
    charge = Counter(case for _, (case, _) in affectation)
    mots = []
    for (suite, (case, fleche)), reponse in zip(affectation, reponses):
        for (l, c), lettre in zip(suite, reponse):
            solution[l][c] = lettre
        possibles = lexique.definitions[reponse]
        prioritaire = lexique.prioritaires[len(reponse)] >> lexique.index[len(reponse)][reponse] & 1
        if prioritaire:
            possibles = [d for d in possibles if d.split == "test"] or possibles
        if charge[case] == 2:  # demi-case : on préfère une définition courte, donc lisible
            possibles = [d for d in possibles if len(d.texte) <= 22] or [min(possibles, key=lambda d: len(d.texte))]
        mots.append(Mot(alea.choice(possibles), fleche, case, suite))
    return Grille(lignes, colonnes, solution, mots)


# --------------------------------------------------------------------------- validation


def valider(grille: Grille) -> list[str]:
    """Liste les erreurs d'une grille (vide si valide), en relisant tout depuis la solution."""
    erreurs = []
    noires = [[lettre is None for lettre in rang] for rang in grille.solution]
    attendues = set(suites(noires))
    decrites = [m.cases for m in grille.mots]
    if set(decrites) != attendues or len(decrites) != len(attendues):
        erreurs.append("les mots décrits ne correspondent pas aux suites de lettres")
    couvertes = {case for s in attendues for case in s}
    par_case: dict[Case, int] = defaultdict(int)
    for mot in grille.mots:
        lu = "".join(grille.solution[l][c] or "?" for l, c in mot.cases)
        if lu != mot.definition.reponse:
            erreurs.append(f"{lu} ne correspond pas à {mot.definition.reponse}")
        (dl, dc), (sl, sc) = mot.case_definition, mot.fleche.sortie
        if (dl + sl, dc + sc) != mot.cases[0]:
            erreurs.append(f"la flèche de {lu} ne mène pas à sa première lettre")
        if (mot.cases[1][0] - mot.cases[0][0], mot.cases[1][1] - mot.cases[0][1]) != mot.fleche.lecture:
            erreurs.append(f"le sens de lecture de {lu} est faux")
        par_case[mot.case_definition] += 1
    for l, rang in enumerate(noires):
        for c, noire in enumerate(rang):
            if noire and not 1 <= par_case[l, c] <= 2:
                erreurs.append(f"case définition ({l}, {c}) : {par_case[l, c]} définition(s)")
            if not noire and (l, c) not in couvertes:
                erreurs.append(f"case lettre ({l}, {c}) hors de tout mot")
    reponses = [m.definition.reponse for m in grille.mots]
    if len(set(reponses)) != len(reponses):
        erreurs.append("un mot figure deux fois")
    return erreurs
