from steel_coil_scheduling.geometry.loading import has_feasible_layout, loading_catalog


def test_existence_search_matches_catalog():
    vehicle = {'max_load': 10, 'deck_width': 4, 'deck_length': 4}
    a = {'mass': 2, 'width': 1, 'length': 2, 'mixing_class': 'p0'}
    b = {'mass': 2, 'width': 1, 'length': 2, 'mixing_class': 'p0'}
    assert len(loading_catalog(vehicle, [a, b])['patterns']) > 0
    assert has_feasible_layout(vehicle, [a, b])


def test_existence_search_rejects_overweight_and_mix():
    vehicle = {'max_load': 2, 'deck_width': 4, 'deck_length': 4}
    a = {'mass': 2, 'width': 1, 'length': 2, 'mixing_class': 'p0'}
    b = {'mass': 2, 'width': 1, 'length': 2, 'mixing_class': 'p1'}
    assert not has_feasible_layout(vehicle, [a, b])
    assert not has_feasible_layout(vehicle, [a, a])