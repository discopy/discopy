from discopy import cocartesian, comarkov, feedback, hypergraph, mergenoise


def test_hierarchy():
    assert issubclass(cocartesian.Diagram, comarkov.Diagram)
    assert issubclass(comarkov.Diagram, mergenoise.Diagram)
    for module in (feedback.comarkov, hypergraph):
        assert issubclass(module.Diagram, mergenoise.Diagram)
        assert not issubclass(module.Diagram, comarkov.Diagram)

    for module in (mergenoise, comarkov, cocartesian):
        X, Y = map(module.Ty, "XY")
        f = module.Box("f", X, Y)
        merge, noise = module.Diagram.merge, module.Diagram.noise
        equation = module.Diagram.Equation
        assert equation(X @ noise(X) >> merge(X), module.Id(X))
        assert bool(equation(noise(X) >> f, noise(Y))) == (
            module is not mergenoise)
        assert bool(equation(merge(X) >> f, f @ f >> merge(Y))) == (
            module is cocartesian)


def test_partial_noise():
    X, Y = map(comarkov.Ty, "XY")
    f = comarkov.Box("f", X @ X, Y)
    state = comarkov.Box("s", comarkov.Ty(), X)
    left, right = X @ state >> f, state @ X >> f
    assert comarkov.Equation(left, X @ comarkov.Noise(X) >> f)
    assert not comarkov.Equation(left, right)
