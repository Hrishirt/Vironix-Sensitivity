"""Plain-English explanation of a sensitivity prediction via LangChain.

Uses an OpenAI chat model when ``OPENAI_API_KEY`` is configured; otherwise falls
back to a deterministic, template-based summary so the API works fully offline.
"""
from __future__ import annotations

from dataclasses import dataclass

from drug_pipeline.config import get_settings
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are a cancer pharmacogenomics assistant. Given a model's drug-sensitivity "
    "prediction for a cancer cell line and the SHAP feature attributions that drove "
    "it, write a concise, plain-English rationale (3-5 sentences) for why the drug "
    "may or may not work. Reference the specific genes and that they are the model's "
    "drivers, not established clinical fact. Be measured and explicitly note this is "
    "a research model, not medical advice."
)

_HUMAN_TEMPLATE = """Cell line: {cell_line}
Drug: {drug_name} (SMILES: {smiles})
Annotated drug target: {target}
Annotated target pathway: {target_pathway}
Predicted ln(IC50): {ln_ic50:.3f}  ->  IC50 ~ {ic50_um:.3g} uM
Classification: {sensitivity} (threshold ln IC50 = {threshold:.3f})

Top gene drivers (gene: SHAP impact on ln IC50; negative => more sensitive):
{gene_lines}

Top drug-structure drivers (Morgan bit: SHAP impact):
{drug_lines}

If the annotated target/pathway genes appear among the drivers, note that the
model's reasoning is consistent with the drug's known mechanism. Write the
rationale now."""


@dataclass
class SummaryInput:
    cell_line: str
    drug_name: str | None
    smiles: str
    ln_ic50: float
    ic50_um: float
    sensitivity: str
    threshold: float
    top_genes: list[dict]
    top_drug_features: list[dict]
    target: str | None = None
    target_pathway: str | None = None


def _format_genes(genes: list[dict]) -> str:
    if not genes:
        return "  (no gene attributions available)"
    return "\n".join(f"  - {g['name']}: {g['shap']:+.4f}" for g in genes)


def _format_drug(features: list[dict]) -> str:
    if not features:
        return "  (no drug attributions available)"
    return "\n".join(f"  - {f['name']}: {f['shap']:+.4f}" for f in features)


def _template_summary(data: SummaryInput) -> str:
    """Deterministic fallback summary (no LLM)."""
    direction = "sensitive to" if data.sensitivity == "sensitive" else "resistant to"
    genes = ", ".join(g["name"] for g in data.top_genes[:5]) or "no specific genes"
    drug_label = data.drug_name or "the queried compound"
    lead = (
        f"The model predicts that {data.cell_line} is likely {direction} {drug_label} "
        f"(predicted IC50 ~ {data.ic50_um:.3g} uM; ln IC50 {data.ln_ic50:.2f} vs. "
        f"threshold {data.threshold:.2f})."
    )
    drivers = (
        f" The strongest expression drivers of this prediction were {genes}, "
        f"alongside structural features of the drug's Morgan fingerprint."
    )
    mechanism = ""
    if data.target_pathway and str(data.target_pathway).lower() not in {"nan", "none", ""}:
        mechanism = (
            f" {drug_label} is annotated as acting on {data.target} "
            f"({data.target_pathway} pathway)."
        )
    caveat = (
        " These drivers reflect the model's learned associations, not established "
        "clinical evidence. This is a research tool and not medical advice."
    )
    return lead + drivers + mechanism + caveat


def _llm_summary(data: SummaryInput) -> str:
    """Generate the summary with a LangChain chat model."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.openai_api_key,
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", _SYSTEM_PROMPT), ("human", _HUMAN_TEMPLATE)]
    )
    chain = prompt | llm
    result = chain.invoke(
        {
            "cell_line": data.cell_line,
            "drug_name": data.drug_name or "unknown",
            "smiles": data.smiles,
            "target": data.target or "unknown",
            "target_pathway": data.target_pathway or "unknown",
            "ln_ic50": data.ln_ic50,
            "ic50_um": data.ic50_um,
            "sensitivity": data.sensitivity,
            "threshold": data.threshold,
            "gene_lines": _format_genes(data.top_genes),
            "drug_lines": _format_drug(data.top_drug_features),
        }
    )
    return result.content if hasattr(result, "content") else str(result)


def summarize(data: SummaryInput) -> str:
    """Return a plain-English rationale, using the LLM when configured."""
    settings = get_settings()
    if settings.openai_api_key:
        try:
            return _llm_summary(data)
        except Exception as exc:
            logger.warning("LLM summary failed (%s); falling back to template.", exc)
    return _template_summary(data)
