from src.preprocessing import (_dehyphenate, clean_text, drop_excluded_sections, guess_language, is_excluded_section,
                               merge_continuations, normalize_unicode, parse_intechopen_html, remove_citation_markers,
                               repair_replacement_chars)


def test_unicode_keeps_medical_symbols_and_fixes_ligatures():
    s = normalize_unicode("ﬁbroblasts 5 µg/kg ≥ 2 ± 0.5 °C m²")
    assert s == "fibroblasts 5 µg/kg ≥ 2 ± 0.5 °C m²"


def test_symbol_font_greek_letters_are_restored():
    assert normalize_unicode("TNF- and IFN-") == "TNF-α and IFN-γ"


def test_wiley_umlaut_glyph():
    assert normalize_unicode("Universit€atsklinik") == "Universitätsklinik"


def test_citation_markers_removed_but_numbers_negations_kept():
    s = clean_text("Methotrexate 7.5 mg weekly is not first line [12, 13] in children [3–5].")
    assert s == "Methotrexate 7.5 mg weekly is not first line in children."
    assert remove_citation_markers("dose (0.05%) [1]") == "dose (0.05%)"


def test_dehyphenation_uses_document_vocabulary():
    vocab = {"inflammation"}
    assert _dehyphenate("inflam-\nmation", vocab) == "inflammation"
    assert _dehyphenate("anti-\ninflammatory", vocab) == "anti-inflammatory"


def test_excluded_sections():
    for h in ["References", "6. Acknowledgments", "Conflict of interest", "General References", "Disclaimer"]:
        assert is_excluded_section(h), h
    for h in ["3. Treatment", "Clinical features", "Diagnosis"]:
        assert not is_excluded_section(h), h


HTML = """
<html><body><nav>Menu Home Books</nav><div class="intro"><h2>Abstract</h2><div class="body"><p id="p1">Vitiligo is an
acquired depigmenting disorder [1].</p></div></div>
<div class="reader-body">
 <div class="section" id="sec_1"><h2 class="heading">1. Introduction</h2><p id="p2">Melanocytes are lost.</p>
   <div class="ads">BUY NOW</div>
   <ul><li>segmental</li><li>non-segmental</li></ul>
   <div class="section" id="sec_1_2"><h3 class="heading">1.1 Epidemiology</h3><p id="p3">Prevalence 0.5-2%.</p></div>
 </div>
 <div class="section" id="sec_2"><h2 class="heading">Acknowledgments</h2><p>We thank our funders.</p></div>
 <div class="section" id="sec_3"><h2 class="heading">2. Treatment</h2>
   <div class="table-wrap" id="tab1"><div class="table-caption">Table 1. Options</div>
   <table><tr><th>Drug</th><th>Dose</th></tr><tr><td>Tacrolimus</td><td>0.1%</td></tr></table></div>
   <figure><figcaption><h4>Figure 1.</h4><p>Repigmentation.</p></figcaption></figure>
 </div>
</div><footer>Cookies</footer></body></html>
"""


def test_html_parser_structure_and_boilerplate():
    blocks = parse_intechopen_html(HTML)
    texts = [b["text"] for b in blocks]
    assert "Vitiligo is an acquired depigmenting disorder." in texts[0]
    assert not any("BUY NOW" in t or "Menu" in t or "Cookies" in t or "funders" in t for t in texts)
    assert "- segmental\n- non-segmental" in texts
    sub = next(b for b in blocks if b["text"] == "Prevalence 0.5-2%.")
    assert sub["section_path"] == ["1. Introduction", "1.1 Epidemiology"] and sub["anchor"] == "p3"
    table = next(b for b in blocks if b["kind"] == "table")
    assert "Tacrolimus | 0.1%" in table["text"] and table["section_path"] == ["2. Treatment"]
    assert any(b["kind"] == "caption" and "Repigmentation" in b["text"] for b in blocks)


def test_empty_html_gives_no_blocks():
    assert parse_intechopen_html("<html><body></body></html>") == []


def test_merge_continuations():
    blocks = [{"kind": "list", "text": "- Phototherapy (e.g. azathioprine,", "section_path": ["A"], "page": 1},
              {"kind": "list", "text": "- ciclosporin) for severe cases", "section_path": ["A"], "page": 2},
              {"kind": "list", "text": "- Emollients.", "section_path": ["A"], "page": 2}]
    out, n = merge_continuations(blocks)
    assert n == 1 and len(out) == 2
    assert out[0]["text"] == "- Phototherapy (e.g. azathioprine, ciclosporin) for severe cases"
    assert out[0]["page_end"] == 2


def test_drop_references_in_pdf():
    blocks = [{"kind": "paragraph", "text": f"p{i}", "section_path": [], "page": 1, "level": 1} for i in range(8)]
    blocks += [{"kind": "heading", "text": "References", "section_path": ["References"], "page": 9, "level": 1},
               {"kind": "paragraph", "text": "1. Smith J.", "section_path": ["References"], "page": 9}]
    out, removed = drop_excluded_sections(blocks)
    assert removed == 2 and len(out) == 8


def test_repair_replacement_chars():
    md, n = repair_replacement_chars("cells produce TNF-� and IL-17", "cells produce TNF- and IL-17")
    assert n == 1 and md == "cells produce TNF-α and IL-17"


def test_language_guess():
    assert guess_language("The skin is the largest organ of the body and it protects us.")[0] == "en"


def test_converter_markers_and_emails_are_removed():
    from src.preprocessing import clean_text
    out = clean_text("Example: <!-- Start of picture text --> Psoriasis <!-- End of picture text --> contact x.y@mail.com")
    assert "<!--" not in out and "Psoriasis" in out and "@" not in out


def test_table_of_contents_detection_is_specific():
    from src.preprocessing import _is_table_of_contents
    toc = ["Preface | 5", "Foreword | 5", "Essential skills | 7", "Background | 23", "Eczema | 48"]
    score = ["Age >40 years | 1", "Malignancy | 1", "Heart rate >120/min | 1", "Urea | 1", "Bicarbonate | 1"]
    assert _is_table_of_contents(toc, page=4)
    assert not _is_table_of_contents(score, page=5)        # clinical score table must be kept
    assert not _is_table_of_contents(toc, page=40)         # contents tables only occur in front matter
    assert not _is_table_of_contents(toc, page=None)       # HTML blocks have no page


def test_bibliography_and_publisher_boilerplate_sections_are_excluded():
    from src.preprocessing import is_excluded_section
    for h in ["XI References", "Uncategorized References", "How to reference", "5 Literature", "InTech Europe",
              "CRediT authorship contribution statement"]:
        assert is_excluded_section(h), h
    for h in ["1.2 Literature research", "Treatment", "Clinical features"]:
        assert not is_excluded_section(h), h


def test_dotted_leader_contents_lines_are_detected():
    from src.preprocessing import _is_dotted_toc
    assert _is_dotted_toc("Introduction..........................5 Surgery...........................22")
    assert not _is_dotted_toc("Permethrin 5% cream is applied head to toe and washed off after 8-12 hours.")


def test_mid_line_underlined_title_starts_a_new_section():
    from src.preprocessing import markdown_pages_to_blocks
    md = ("● Oral retinoids (for severe acne) **<u>Psoriasis</u>** **_Description_** ● A chronic inflammatory skin disease\n\n"
          "**_Management_**\n\n● Topical treatments")
    blocks, _ = markdown_pages_to_blocks([{"page": 51, "markdown": md}])
    headings = [b["text"] for b in blocks if b["kind"] == "heading"]
    assert "Psoriasis" in headings
    psoriasis_text = [b for b in blocks if b["kind"] != "heading" and "chronic inflammatory" in b["text"]]
    assert psoriasis_text and psoriasis_text[0]["section_path"][-1] == "Psoriasis"


def test_symbol_font_digits_and_signs_are_mapped():
    from src.preprocessing import clean_text
    assert clean_text("Adalimumab ( mg)  IL-17") == "Adalimumab® (10 mg) ↑ IL-17"
