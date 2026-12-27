from claimarena.pattern import PatternModel
from prove_model import examples, main, one_tree


def test_the_walk_through_gives_the_same_score_as_the_model(capsys):
    m = PatternModel.load()
    (_, honest), (_, fake) = examples(m)
    for row in (honest, fake):
        assert abs(sum(one_tree(t, row)[1] for t in m.trees) / len(m.trees) - m.risk(row)) < 1e-9
    assert m.risk(honest) < m.alarm < m.risk(fake)
    main(train=False)
    assert "Trees in the file: 200" in capsys.readouterr().out
