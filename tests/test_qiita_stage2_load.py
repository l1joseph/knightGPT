# tests/test_qiita_stage2_load.py
"""Unit tests for the Qiita Stage 2 metadata load script."""

import csv
import tempfile
from pathlib import Path

import pytest


def _write_csv(rows: list[dict], fieldnames: list[str]) -> Path:
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="")
    writer = csv.DictWriter(tmp, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    tmp.close()
    return Path(tmp.name)


@pytest.mark.unit
def test_parse_metadata_csv_normal_row():
    from scripts.qiita_stage2_load import parse_metadata_csv

    path = _write_csv(
        [{
            "study_id": "77", "study_title": "A core gut microbiome",
            "study_abstract": "The human distal gut, harbours microbes.",
            "study_description": "desc", "study_alias": "turnbaugh_twins",
            "funding": "", "ebi_study_accession": "",
            "pi_name": "Jeff Gordon", "pi_email": "jgordon@wustl.edu",
            "pi_affiliation": "Washington University",
        }],
        fieldnames=["study_id", "study_title", "study_abstract", "study_description",
                    "study_alias", "funding", "ebi_study_accession", "pi_name",
                    "pi_email", "pi_affiliation"],
    )

    rows = parse_metadata_csv(path)

    assert rows == [{
        "study_id": 77, "study_title": "A core gut microbiome",
        "study_abstract": "The human distal gut, harbours microbes.",
        "study_description": "desc", "study_alias": "turnbaugh_twins",
        "funding": None, "ebi_study_accession": None,
        "pi_name": "Jeff Gordon", "pi_email": "jgordon@wustl.edu",
        "pi_affiliation": "Washington University",
    }]


@pytest.mark.unit
def test_parse_metadata_csv_skips_malformed_study_id():
    from scripts.qiita_stage2_load import parse_metadata_csv

    path = _write_csv(
        [
            {"study_id": "not_a_number", "study_title": "bad", "study_abstract": "",
             "study_description": "", "study_alias": "", "funding": "",
             "ebi_study_accession": "", "pi_name": "", "pi_email": "", "pi_affiliation": ""},
            {"study_id": "94", "study_title": "good", "study_abstract": "",
             "study_description": "", "study_alias": "", "funding": "",
             "ebi_study_accession": "", "pi_name": "", "pi_email": "", "pi_affiliation": ""},
        ],
        fieldnames=["study_id", "study_title", "study_abstract", "study_description",
                    "study_alias", "funding", "ebi_study_accession", "pi_name",
                    "pi_email", "pi_affiliation"],
    )

    rows = parse_metadata_csv(path)

    assert len(rows) == 1
    assert rows[0]["study_id"] == 94


@pytest.mark.unit
def test_parse_publications_csv_doi_and_pmid_rows():
    from scripts.qiita_stage2_load import parse_publications_csv

    path = _write_csv(
        [
            {"study_id": "77", "publication": "10.1038/nature07540", "is_doi": "t"},
            {"study_id": "77", "publication": "19043404", "is_doi": "f"},
        ],
        fieldnames=["study_id", "publication", "is_doi"],
    )

    rows = parse_publications_csv(path)

    assert rows == [
        {"study_id": 77, "publication": "10.1038/nature07540", "is_doi": True},
        {"study_id": 77, "publication": "19043404", "is_doi": False},
    ]


@pytest.mark.unit
def test_parse_publications_csv_skips_malformed_study_id():
    from scripts.qiita_stage2_load import parse_publications_csv

    path = _write_csv(
        [
            {"study_id": "oops", "publication": "10.1038/x", "is_doi": "t"},
            {"study_id": "94", "publication": "10.1038/y", "is_doi": "t"},
        ],
        fieldnames=["study_id", "publication", "is_doi"],
    )

    rows = parse_publications_csv(path)

    assert len(rows) == 1
    assert rows[0]["study_id"] == 94


@pytest.mark.unit
def test_normalize_doi_bare_doi_passthrough():
    from scripts.qiita_stage2_load import _normalize_doi

    assert _normalize_doi("10.1038/nature07540") == "10.1038/nature07540"


@pytest.mark.unit
def test_normalize_doi_strips_https_doi_org_prefix():
    from scripts.qiita_stage2_load import _normalize_doi

    assert (
        _normalize_doi("https://doi.org/10.3389/fphys.2020.524833")
        == "10.3389/fphys.2020.524833"
    )


@pytest.mark.unit
def test_normalize_doi_strips_doi_colon_prefix():
    from scripts.qiita_stage2_load import _normalize_doi

    assert _normalize_doi("doi:10.1016/j.soilbio.2010.08.011") == "10.1016/j.soilbio.2010.08.011"


@pytest.mark.unit
def test_normalize_doi_lowercases_uppercase_prefix_and_doi():
    from scripts.qiita_stage2_load import _normalize_doi

    assert _normalize_doi("DOI:10.1128/mSystems.00750-21") == "10.1128/msystems.00750-21"


@pytest.mark.unit
def test_normalize_doi_strips_schemeless_doi_org_prefix():
    from scripts.qiita_stage2_load import _normalize_doi

    assert _normalize_doi("doi.org/10.1371/journal.pone.0239681") == "10.1371/journal.pone.0239681"


@pytest.mark.unit
def test_looks_like_doi_true_for_real_doi():
    from scripts.qiita_stage2_load import _looks_like_doi

    assert _looks_like_doi("10.1038/nature07540") is True


@pytest.mark.unit
def test_looks_like_doi_false_for_bare_pmid_digits():
    from scripts.qiita_stage2_load import _looks_like_doi

    assert _looks_like_doi("21085198") is False


@pytest.mark.unit
def test_looks_like_doi_false_for_missing_registrant_prefix():
    from scripts.qiita_stage2_load import _looks_like_doi

    assert _looks_like_doi("1021/pr4001702. epub 2013 may 23") is False
