"""학습 겹침 찾기(contam)와 채점의 군집 표준오차·깨끗한 점수 변형."""
import json, math

from hanparse_vl import bench, contam

P1 = "정부는 올해 하반기부터 중소기업 지원 사업을 대폭 확대하기로 했다고 밝혔다"
P2 = "이번 사업은 전국 모든 시군구에서 동시에 접수를 받을 예정이며 자세한 내용은 누리집에서 볼 수 있다"
P3 = "전혀 다른 내용의 문단으로 학습 글에는 어디에도 나오지 않는 문장이다 길이를 채운다"


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "BL", tmp_path)
    pages = [{"id": "a", "elements": [{"type": "para", "text": P1}, {"type": "para", "text": P2}, {"type": "para", "text": "짧다"}]},
             {"id": "b", "elements": [{"type": "para", "text": P3}]},
             {"id": "c", "elements": [{"type": "table", "text": P1}]}]
    (tmp_path / "gt_dev.json").write_text(json.dumps(pages, ensure_ascii=False))
    tr = tmp_path / "train.jsonl"
    recs = [{"messages": [{"role": "user", "content": P3}, {"role": "assistant", "content": P1 + "\n" + P2}]},
            {"messages": [{"role": "assistant", "content": [{"type": "text", "text": "다른 글"}]}]}]
    tr.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n")
    return tr


def test_contam_hits_ratio_and_file(tmp_path, monkeypatch):
    tr = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", ["contam", "--train", str(tr), "--sets", "dev"])
    contam.main()
    out = json.loads((tmp_path / "contam_dev.json").read_text())
    assert out["train_records"] == 2 and out["contaminated"] == ["a"]
    assert set(out["pages"]) == {"a", "b"}  # 표만 있는 쪽·짧은 문단만 있는 쪽은 뺀다
    a = out["pages"]["a"]
    assert a["paras"] == 2 and a["hit"] == 2 and a["ratio"] == 1.0
    assert out["pages"]["b"]["hit"] == 0 and out["pages"]["b"]["ratio"] == 0.0


def test_bench_reads_clean_variant(tmp_path, monkeypatch):
    tr = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", ["contam", "--train", str(tr), "--sets", "dev"])
    contam.main()
    out = tmp_path / "pred" / "m"; out.mkdir(parents=True)
    (out / "a.md").write_text(P1)          # 오염 쪽: 일부만 맞음
    (out / "b.md").write_text(P3)          # 깨끗한 쪽: 완전 일치
    bench.score("m", gset="dev")
    agg = json.loads((out / "_score_dev.json").read_text())["agg"]
    assert agg["contam_pages"] == 1 and agg["clean_pages"] == 1
    assert agg["text_1mCER_clean"] == 1.0 and agg["text_1mCER"] < 1.0
    assert agg["contam_train"] == [str(tr)]


def test_no_contam_file_adds_nothing(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    out = tmp_path / "pred" / "m"; out.mkdir(parents=True)
    (out / "b.md").write_text(P3)
    bench.score("m", gset="dev")
    agg = json.loads((out / "_score_dev.json").read_text())["agg"]
    assert "contam_pages" not in agg and "text_1mCER_clean" not in agg


def test_cluster_of():
    assert bench.cluster_of("chart2_156787903_p9_t0_c0") == "156787903"
    assert bench.cluster_of("chart2_synth_00055") == "chart2_synth_00055"


def test_cluster_se_mean_matches_plain_when_singletons():
    v = [0.2, 0.5, 0.9, 1.0, 0.4]
    n = len(v); m = sum(v) / n
    s = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    assert abs(bench.cluster_se_mean(v, list("abcde")) - s / math.sqrt(n)) < 1e-12
    assert bench.cluster_se_mean(v, ["x"] * n) is None
    assert bench.cluster_se_mean([0.1, None, 0.3], ["a", "b", "c"]) is not None


def test_cluster_se_ratio():
    a, b = [1, 2, 0, 3], [2, 2, 1, 4]
    r = sum(a) / sum(b)
    e = [x - r * y for x, y in zip(a, b)]
    want = math.sqrt(4 / 3 * sum(x * x for x in e)) / sum(b)
    assert abs(bench.cluster_se_ratio(a, b, list("abcd")) - want) < 1e-12
    assert bench.cluster_se_ratio(a, b, ["x"] * 4) is None
    assert bench.cluster_se_ratio([0], [0], ["x"]) is None
    # 같은 군집 안 잔차는 합쳐진다
    assert bench.cluster_se_ratio(a, b, ["x", "x", "y", "y"]) != bench.cluster_se_ratio(a, b, list("abcd"))


def test_chart_agg_has_source_and_cluster_stats(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "BL", tmp_path)
    def pg(i):
        return {"id": i, "elements": [{"type": "chart", "kind": "bar", "labels": True, "cats": ["가"], "series": [["값", [5]]]}]}
    ids = ["chart2_111111_p1_t0_c0", "chart2_111111_p2_t0_c0", "chart2_222222_p1_t0_c0", "chart2_synth_00001"]
    (tmp_path / "gt_ch.json").write_text(json.dumps([pg(i) for i in ids]))
    out = tmp_path / "pred" / "m"; out.mkdir(parents=True)
    for i in ids:
        (out / f"{i}.md").write_text("<table><tr><td>구분</td><td>값</td></tr><tr><td>가</td><td>5</td></tr></table>")
    bench.score("m", gset="ch")
    d = json.loads((out / "_score_ch.json").read_text())
    agg = d["agg"]
    assert agg["clusters"] == 3 and set(agg["by_source"]) == {"real", "synth"}
    assert agg["by_source"]["real"]["pages"] == 3 and agg["by_source"]["real"]["clusters"] == 2
    assert agg["by_source"]["synth"]["chart_value_se"] is None
    assert agg["desc_claims_ok"] == 0 and agg["desc_fact_se"] is None
    assert d["pages"][0]["cluster"] == "111111" and d["pages"][3]["source"] == "synth"
