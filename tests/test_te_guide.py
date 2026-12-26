"""Ручной слой не выдаёт геометрию точек за проверенную волну."""
import math

import pytest
from fastapi.testclient import TestClient

from analysis.te_guide import SECTIONS, WAVE_CARDS
from analysis.te_fib_reference import calculate_levels, check_clusters
from analysis.te_manual_check import PATTERNS, check_combination, check_points
from web.app import app


def results(pattern, points):
    return {item["label"]: item["result"] for item in check_points(pattern, points)["checks"]}


def test_all_requested_topics_and_cards_present():
    assert [len(topics) for _, topics in SECTIONS] == [1, 6, 10, 4, 5, 5]
    assert "Гармония и иерархия" in [title for _, topics in SECTIONS for title, *_ in topics]
    assert "Окно возможностей" in [title for _, topics in SECTIONS for title, *_ in topics]
    titles = [title for _, topics in SECTIONS for title, *_ in topics]
    assert "Общие правила волн" in titles
    assert "Обычный флет" in titles
    assert "Расширяющийся треугольник" in titles
    assert "Дивергенция" in titles
    assert "Кластер" in titles
    for _, topics in SECTIONS:
        for title, rules, recommendations, engine in topics:
            assert title and engine
            assert rules or recommendations
    assert set(WAVE_CARDS) == set("12345ABCDEWXY")
    assert "треугольник" in WAVE_CARDS["X"][0][1]
    assert "диагональ" in WAVE_CARDS["A"][0][1]
    assert "флет" in WAVE_CARDS["A"][1][1]


@pytest.mark.parametrize("points", [
    [100, 120, 110, 145, 130, 150],
    [300, 280, 290, 255, 270, 250],
])
def test_impulse_in_both_directions_and_unverified_children(points):
    checks = results("impulse", points)
    assert checks["Окончание второй не проходит начало первой"] == "PASS"
    assert checks["Третья проходит окончание первой"] == "PASS"
    assert checks["Окончание четвёртой не касается первой"] == "PASS"
    assert checks["Третья волна не самая короткая"] == "PASS"
    assert checks["Внутренние волны и положение модели"] == "UNKNOWN"


def test_impulse_touch_and_disputed_length_measurement():
    touching = results("impulse", [100, 120, 110, 145, 120, 150])
    assert touching["Окончание четвёртой не касается первой"] == "FAIL"
    different_scales = results("impulse", [100, 200, 150, 245, 225, 325])
    assert different_scales["Третья волна не самая короткая"] == "UNKNOWN"


def test_diagonal_truncation_depends_on_kind():
    points = [100, 130, 110, 135, 120, 134]
    ending = results("ending_contracting", points)
    leading = results("leading_contracting", points)
    assert ending["Пятая короче третьей"] == "PASS"
    assert ending["Окончание пятой"] == "UNKNOWN"
    assert leading["Пятая проходит окончание третьей"] == "FAIL"
    expanding = results("leading_expanding", [100, 120, 112, 140, 118, 150])
    assert expanding["Третья длиннее первой"] == "PASS"
    assert expanding["Четвёртая длиннее второй"] == "PASS"
    assert expanding["Пятая длиннее третьей"] == "PASS"


@pytest.mark.parametrize("pattern,points,rule", [
    ("zigzag", [150, 120, 140, 100], "C проходит окончание A"),
    ("zigzag", [100, 130, 110, 150], "C проходит окончание A"),
    ("double_zigzag", [150, 120, 140, 100], "Y проходит окончание W"),
    ("expanded_flat", [150, 130, 155, 120], "C относительно окончания A"),
    ("running_flat", [150, 130, 155, 135], "C относительно окончания A"),
    ("symmetric_triangle", [160, 140, 155, 145, 152, 148], "D относительно B"),
    ("expanding_triangle", [160, 140, 155, 130, 165, 120], "D относительно B"),
])
def test_correction_geometries(pattern, points, rule):
    checks = results(pattern, points)
    assert checks[rule] == "PASS"
    assert checks["Внутренние волны и положение модели"] == "UNKNOWN"


def test_ordinary_flat_and_horizontal_side_remain_honest():
    flat = results("regular_flat", [150, 130, 149, 131])
    assert flat["B не проходит начало A"] == "PASS"
    assert flat["B откатывает не меньше 90% A"] == "PASS"
    assert flat["C около окончания A"] == "PASS"
    shallow = results("regular_flat", [150, 130, 140, 131])
    assert shallow["B откатывает не меньше 90% A"] == "FAIL"
    approximate = results("horizontal_triangle", [160, 140, 155, 145, 154.9, 148])
    assert approximate["Сторона B–D горизонтальна"] == "UNKNOWN"
    exact = results("horizontal_triangle", [160, 140, 155, 145, 155, 148])
    assert exact["Сторона B–D горизонтальна"] == "PASS"


def test_equal_flat_boundary_is_not_silently_classified():
    checks = results("running_flat", [150, 130, 155, 130])
    assert checks["C относительно окончания A"] == "UNKNOWN"


def test_connector_form_is_not_confused_with_main_legs():
    checked = check_combination("double_three", ["flat", "zigzag", "zigzag"])
    checks = {item["label"]: item["result"] for item in checked["checks"]}
    assert checks["Форма W"] == "PASS"
    assert checks["Соединительная X"] == "PASS"
    assert checks["Форма Y"] == "PASS"
    assert checks["Название сочетания"] == "PASS"
    assert checks["Подтверждение выбранных форм"] == "UNKNOWN"


def test_connector_triangle_and_double_zigzag_classification():
    double = check_combination("double_zigzag", ["zigzag", "triangle", "zigzag"])
    assert {item["label"]: item["result"] for item in double["checks"]}["Соединительная X"] == "PASS"
    triple = check_combination("triple_three", ["flat", "triangle", "flat", "zigzag", "triangle"])
    assert {item["label"]: item["result"] for item in triple["checks"]}["Соединительная X1"] == "FAIL"
    named_wrong = check_combination("double_three", ["zigzag", "flat", "zigzag"])
    assert {item["label"]: item["result"] for item in named_wrong["checks"]}["Название сочетания"] == "FAIL"


def test_combination_unknown_and_nested_are_distinct():
    checked = check_combination("double_three", ["unknown", "triangle", "combination"])
    checks = {item["label"]: item["result"] for item in checked["checks"]}
    assert checks["Форма W"] == "UNKNOWN"
    assert checks["Форма Y"] == "FAIL"
    assert checks["Соединительная X"] == "PASS"
    assert checks["Название сочетания"] == "UNKNOWN"


@pytest.mark.parametrize("start,end,expected", [(100, 200, 150), (200, 100, 150)])
def test_fibonacci_retracement_mirrors_both_directions(start, end, expected):
    data = calculate_levels("correction_grid", start, end)
    assert next(row["price"] for row in data["levels"] if row["ratio"] == 0.5) == expected


@pytest.mark.parametrize("start,end,origin,expected", [(100, 200, 150, 250), (200, 100, 150, 50)])
def test_fibonacci_extension_uses_third_point(start, end, origin, expected):
    data = calculate_levels("impulse_extension", start, end, origin)
    assert next(row["price"] for row in data["levels"] if row["ratio"] == 1.0) == expected


def test_fibonacci_requires_valid_points():
    with pytest.raises(ValueError):
        calculate_levels("correction_extension", 100, 120)
    with pytest.raises(ValueError):
        calculate_levels("correction_grid", 100, 100)
    with pytest.raises(ValueError):
        calculate_levels("correction_grid", 100, math.inf)


def test_fibonacci_grid_and_extensions_use_their_distinct_anchors():
    correction = calculate_levels("correction_grid", 245.13, 300.98)
    levels = {row["ratio"]: row["price"] for row in correction["levels"]}
    assert levels[0.236] == pytest.approx(287.7994)
    assert levels[0.618] == pytest.approx(266.4647)
    continuation = calculate_levels("impulse_grid", 120, 110)
    assert continuation["levels"][0]["price"] == pytest.approx(122.72)
    correction_ext = calculate_levels("correction_extension", 120, 110, 140)
    assert next(row["price"] for row in correction_ext["levels"] if row["ratio"] == 1) == pytest.approx(130)
    impulse_ext = calculate_levels("impulse_extension", 100, 120, 110)
    assert next(row["price"] for row in impulse_ext["levels"] if row["ratio"] == 1.618) == pytest.approx(142.36)


def test_cluster_counts_constructions_not_levels():
    same = [{"measurement": "A", "price": 100}, {"measurement": "A", "price": 100.1}]
    assert check_clusters(same, 1) == []
    clusters = check_clusters(same + [{"measurement": "B", "price": 100.2}], 1)
    assert len(clusters) == 1
    assert clusters[0]["hits"] == 2
    assert clusters[0]["measurements"] == ["A", "B"]
    assert len(clusters[0]["levels"]) == 3


def test_cluster_chain_cannot_exceed_full_width():
    levels = [{"measurement": "A", "price": 100}, {"measurement": "B", "price": 100.8}, {"measurement": "C", "price": 101.6}]
    clusters = check_clusters(levels, 1)
    assert len(clusters) == 2
    assert all(cluster["high"] - cluster["low"] <= 1 for cluster in clusters)
    assert {tuple(cluster["measurements"]) for cluster in clusters} == {("A", "B"), ("B", "C")}


def test_cluster_includes_decimal_boundary():
    levels = [{"measurement": "A", "price": 100.1}, {"measurement": "B", "price": 100.2}]
    assert len(check_clusters(levels, 0.1)) == 1


def test_cluster_bad_names_and_width_are_rejected():
    with pytest.raises(ValueError):
        check_clusters([{"measurement":"", "price":100}, {"measurement":"B", "price":101}], 2)
    with pytest.raises(ValueError):
        check_clusters([{"measurement":"A", "price":100}, {"measurement":"B", "price":101}], math.inf)


@pytest.mark.parametrize("pattern,prices", [
    ("unknown", [1, 2, 1, 2]),
    ("zigzag", [1, 2, 1]),
    ("zigzag", [1, 2, 0, 3]),
    ("zigzag", [1, 2, math.inf, 3]),
    ("zigzag", [1, 2, math.nan, 3]),
    ("zigzag", [1, 1, 0.5, 3]),
    ("zigzag", [1, 2, True, 3]),
])
def test_rejects_invalid_input(pattern, prices):
    with pytest.raises(ValueError):
        check_points(pattern, prices)


def test_page_and_local_manual_endpoint():
    client = TestClient(app)
    page = client.get("/te-guide")
    assert page.status_code == 200
    assert "Методичка и проверка волн" in page.text
    assert "Общие правила волн" in page.text
    assert "Обычный флет" in page.text
    assert "Расширяющийся треугольник" in page.text
    assert "Рекомендации" in page.text
    assert all(pattern.title in page.text for pattern in PATTERNS.values())
    assert "/te-guide" in client.get("/").text
    response = client.post("/api/te-guide/check", json={"pattern": "zigzag", "prices": [150, 120, 140, 100]})
    assert response.status_code == 200
    assert response.json()["checks"][-1]["result"] == "UNKNOWN"
    invalid = client.post("/api/te-guide/check", json={"pattern": "zigzag", "prices": [1, 2, 0, 3]})
    assert invalid.status_code == 400
    combo = client.post("/api/te-guide/combination", json={"pattern": "double_three", "forms": ["flat", "zigzag", "zigzag"]})
    assert combo.status_code == 200
    assert combo.json()["checks"][-1]["result"] == "UNKNOWN"
    fib = client.post("/api/te-guide/fibonacci", json={"mode":"correction_grid", "start":100, "end":200})
    assert fib.status_code == 200
    assert next(row["price"] for row in fib.json()["levels"] if row["ratio"] == 0.5) == 150
    clusters = client.post("/api/te-guide/clusters", json={"levels":[{"measurement":"A","price":100},{"measurement":"A","price":100.1}], "width":1})
    assert clusters.status_code == 200
    assert clusters.json()["clusters"] == []
