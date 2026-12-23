from app.api.documents import _log_pdf_header_preview


def test_pdf_header_preview_is_disabled_by_default(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.delenv("DEBUG_PDF_HEADER", raising=False)

    _log_pdf_header_preview("invoice.pdf", "Private invoice text")

    assert capsys.readouterr().out == ""


def test_pdf_header_preview_logs_only_first_30_lines(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setenv("DEBUG_PDF_HEADER", "true")
    document_text = "\n".join(f"line {number}" for number in range(35))

    _log_pdf_header_preview("invoice.pdf", document_text)
    output = capsys.readouterr().out

    assert "Extracted text preview for invoice.pdf" in output
    assert "line 0" in output
    assert "line 29" in output
    assert "line 30" not in output
