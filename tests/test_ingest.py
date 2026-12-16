from controlgraph.ingest.chunking import chunk_manual
from controlgraph.ingest.normalize import find_fault_codes, find_parameters, find_procedures, norm_fault_code
from controlgraph.ingest.pdf import parse_pdf


def test_fault_code_normalization():
    assert norm_fault_code("F1") == "F0001"
    assert norm_fault_code("f 0002") == "F0002"
    assert norm_fault_code("Fault 12") == "F0012"
    assert find_fault_codes("got fault 7 then F0002 and F 3") == ["F0007", "F0002", "F0003"]
    assert find_procedures("see pr-3 and PR-12") == ["PR-03", "PR-12"]
    assert find_parameters("set P2.04 and p3.10") == ["P2.04", "P3.10"]


def test_pdf_parsing_removes_headers_and_keeps_pages(manuals):
    m = parse_pdf(manuals[0])
    assert m.family == "XD-200"
    texts = [l.text for l in m.lines]
    assert not any("Page" in t and "confidential" in t for t in texts), "footer leaked"
    assert not any(t.startswith(m.title + "  |") for t in texts), "header leaked"
    assert "1 Introduction" in texts                       # heading not merged into paragraph
    assert max(l.page for l in m.lines) > 1


def test_safety_step_repeated_on_many_pages_survives(manuals):
    m = parse_pdf(manuals[0])
    hits = [l for l in m.lines if "wait 5 minutes and verify" in l.text]
    assert len(hits) >= 4


def test_chunks_follow_fault_structure(manuals):
    chunks = chunk_manual(parse_pdf(manuals[0]))
    faults = [c for c in chunks if c.kind == "fault"]
    assert len(faults) == 10
    f2 = next(c for c in faults if "F0002" in c.section)
    assert "P2.04" in f2.text and "PR-04" in f2.text and "PR-01" in f2.text   # whole entry in one chunk
    assert f2.text.startswith("[XD-200 |")                                   # context header


def test_graph_entities_and_provenance(svc):
    kg = svc.graph.kg
    f = kg.nodes["XD-200:F0002"]
    assert f.props["name"] == "DC link overvoltage" and f.chunk_ids
    assert kg.nodes["XD-700:F0007"].props["name"] == "Encoder signal loss"      # namespaced codes
    assert kg.nodes["XD-200:F0007"].props["name"] == "Braking resistor fault"
    pr03 = kg.nodes["XD-200:PR-03"]
    assert len(pr03.props["steps"]) == 5 and pr03.props["title"] == "Motor insulation check"
    for r in kg.rels.values():
        if r.type in ("HAS_CAUSE", "RESOLVED_BY"):
            assert r.chunk_ids, f"relationship without provenance: {r}"


def test_entity_resolution_does_not_merge_acceleration_and_deceleration(svc):
    causes = [n.props["text"] for n in svc.graph.kg.nodes.values()
              if n.label == "Cause" and n.props["family"] == "XD-200" and "time is too short" in n.props["text"]]
    assert sorted(causes) == ["Acceleration time is too short for the load inertia",
                              "Deceleration time is too short for the load inertia"]


def test_shared_cause_links_multiple_faults(svc):
    faults = svc.graph.faults_linked_to(["XD-200:PR-03"])
    assert {"XD-200:F0001", "XD-200:F0004", "XD-200:F0010"} <= set(faults)
