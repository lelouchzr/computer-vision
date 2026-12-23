import json

import pytest

from motsfleches.cli import analyser, main, repartir

OPTIONS = ["-n", "3", "--lignes", "8", "--colonnes", "7-8", "--taille-image", "500", "--repartition", "34/33/33"]


def lancer(dossier, graine):
    main([*OPTIONS, "--graine", str(graine), "--sortie", str(dossier)])
    return {f.relative_to(dossier).as_posix(): f.read_bytes() for f in dossier.rglob("*") if f.is_file()}


@pytest.fixture(scope="module")
def production(tmp_path_factory):
    return lancer(tmp_path_factory.mktemp("a"), 7)


def test_meme_graine_memes_fichiers(production, tmp_path):
    assert lancer(tmp_path, 7) == production


def test_graine_differente_images_differentes(production, tmp_path):
    autres = lancer(tmp_path, 8)
    images = {v for k, v in production.items() if k.endswith(".jpg")}
    assert images.isdisjoint(v for k, v in autres.items() if k.endswith(".jpg"))


def test_annotations_completes_et_dans_l_image(production):
    jsons = [k for k in production if k.endswith(".json")]
    assert len(jsons) == 3
    for chemin in jsons:
        a = json.loads(production[chemin])
        lignes = production[chemin.replace("annotations/", "labels/").replace(".json", ".txt")].decode().splitlines()
        assert len(lignes) == len(a["cases"]) + len(a["definitions"])
        assert len(a["cases"]) == a["grille"]["lignes"] * a["grille"]["colonnes"]
        for ligne in lignes:
            classe, x, y, w, h = ligne.split()
            x, y, w, h = map(float, (x, y, w, h))
            assert classe in "012" and w > 0 and h > 0
            assert min(x - w / 2, y - h / 2) >= -1e-5 and max(x + w / 2, y + h / 2) <= 1 + 1e-5
        for d in a["definitions"]:
            assert "".join(a["solution"][l][c] for l, c in d["mot"]["cases"]) == d["mot"]["reponse"]


def test_definitions_de_test_absentes_de_train_et_val(production):
    for chemin, contenu in production.items():
        if chemin.endswith(".json") and "/test/" not in chemin:
            assert {d["source"]["split"] for d in json.loads(contenu)["definitions"]} == {"train"}


def test_repartition():
    splits = repartir(25, (0.8, 0.1, 0.1), 0)
    assert len(splits) == 25 and splits.count("train") == 20
    assert repartir(10, (1.0, 0.0, 0.0), 0) == ["train"] * 10


def test_dossier_non_vide_refuse(tmp_path):
    (tmp_path / "a_garder.txt").write_text("x")
    with pytest.raises(SystemExit):
        main(["-n", "1", "--sortie", str(tmp_path)])
    assert (tmp_path / "a_garder.txt").exists()


@pytest.mark.parametrize("arguments", [["--lignes", "4"], ["--lignes", "12-10"], ["--repartition", "80/20"], ["-n", "0"]])
def test_options_invalides(arguments):
    with pytest.raises(SystemExit):
        analyser(arguments)
