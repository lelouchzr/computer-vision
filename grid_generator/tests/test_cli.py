import json

import pytest

from grid_generator.cli import assign_splits, main, parse_arguments

OPTIONS = ["-n", "3", "--rows", "8", "--cols", "7-8", "--image-size", "500", "--split", "34/33/33"]


def run(folder, seed):
    main([*OPTIONS, "--seed", str(seed), "--output", str(folder)])
    return {f.relative_to(folder).as_posix(): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return run(tmp_path_factory.mktemp("a"), 7)


def test_same_seed_gives_same_files(dataset, tmp_path):
    assert run(tmp_path, 7) == dataset


def test_different_seed_gives_different_images(dataset, tmp_path):
    others = run(tmp_path, 8)
    images = {v for k, v in dataset.items() if k.endswith(".jpg")}
    assert images.isdisjoint(v for k, v in others.items() if k.endswith(".jpg"))


def test_annotations_are_complete_and_inside_the_image(dataset):
    paths = [k for k in dataset if k.endswith(".json")]
    assert len(paths) == 3
    for path in paths:
        a = json.loads(dataset[path])
        lines = dataset[path.replace("annotations/", "labels/").replace(".json", ".txt")].decode().splitlines()
        assert len(lines) == len(a["cells"]) + len(a["clues"])
        assert len(a["cells"]) == a["grid"]["rows"] * a["grid"]["cols"]
        for line in lines:
            label, x, y, w, h = line.split()
            x, y, w, h = map(float, (x, y, w, h))
            assert label in "012" and w > 0 and h > 0
            assert min(x - w / 2, y - h / 2) >= -1e-5 and max(x + w / 2, y + h / 2) <= 1 + 1e-5
        for clue in a["clues"]:
            assert "".join(a["solution"][r][c] for r, c in clue["word"]["cells"]) == clue["word"]["answer"]


def test_test_clues_are_absent_from_train_and_val(dataset):
    for path, content in dataset.items():
        if path.endswith(".json") and "/test/" not in path:
            assert {clue["source"]["split"] for clue in json.loads(content)["clues"]} == {"train"}


def test_assign_splits():
    splits = assign_splits(25, (0.8, 0.1, 0.1), 0)
    assert len(splits) == 25 and splits.count("train") == 20
    assert assign_splits(10, (1.0, 0.0, 0.0), 0) == ["train"] * 10


def test_non_empty_folder_is_rejected(tmp_path):
    (tmp_path / "keep_me.txt").write_text("x")
    with pytest.raises(SystemExit):
        main(["-n", "1", "--output", str(tmp_path)])
    assert (tmp_path / "keep_me.txt").exists()


@pytest.mark.parametrize("arguments", [["--rows", "4"], ["--rows", "12-10"], ["--split", "80/20"], ["-n", "0"]])
def test_invalid_options(arguments):
    with pytest.raises(SystemExit):
        parse_arguments(arguments)
