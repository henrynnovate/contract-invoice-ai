
from typing import Any, Optional

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    page_number: Optional[int] = None
    quote: Optional[str] = None


class ExtractedField(BaseModel):
    field_name: str
    original_label: Optional[str] = None
    value: Any = None
    confidence: Optional[float] = None
    evidence: Optional[Evidence] = None


class ExtractedTable(BaseModel):
    table_name: Optional[str] = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    page_number: Optional[int] = None


class DocumentSection(BaseModel):
    heading: Optional[str] = None
    content: str
    page_number: Optional[int] = None


class ExtractedDocument(BaseModel):
    document_type: str = "unknown"

    extracted_fields: list[ExtractedField] = Field(
        default_factory=list
    )

    tables: list[ExtractedTable] = Field(
        default_factory=list
    )

    sections: list[DocumentSection] = Field(
        default_factory=list
    )
