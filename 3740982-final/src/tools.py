"""The four domain-specific callable tools."""
import json

from langchain_core.tools import tool


def build_tools(vector_store, incidents_db, tracer):
    @tool
    def search_knowledge_base(query: str, category: str = "", top_k: int = 5) -> str:
        """Search technical CloudOps documentation, runbooks, SLA policies, architecture,
        security, postmortems and deployment guidelines. Use Russian/English query;
        optional category is sla_policies, runbooks, architecture, security, postmortems, deployment.
        Leave category blank for broad search."""
        with tracer.observe("qdrant-bm25-rrf", "retriever", {"query": query}) as span:
            chunks = vector_store.search(query, top_k=max(1, min(top_k, 10)), category=category)
            span["output"] = tracer.record_chunks(chunks)
        return "\n\n".join(f"[{c.doc_id} | {c.chunk_id} | {c.rrf_score:.5f}]\nИсточник для цитирования: [{c.doc_id}]\n{c.text}" for c in chunks) or "Документы не найдены."

    @tool
    def query_incidents_db(service: str = "", status: str = "", severity: str = "", limit: int = 10) -> str:
        """List or filter operational incident tracker rows in SQLite for incident counts,
        service lists, status, severity and MTTR. For postmortems and historical root-cause
        investigations use search_knowledge_base.
        status: active or resolved; severity: SEV-1 through SEV-4. Blank filters mean all."""
        return json.dumps(incidents_db.query_incidents(service, status, severity, limit), ensure_ascii=False)

    @tool
    def calculate_sla_metrics(downtime_minutes: float, period_days: int = 30, target_sla_pct: float = 99.9,
                              revenue_per_minute_rub: float = 0.0) -> str:
        """Calculate availability, error budget, breach and estimated RUB impact from given downtime."""
        period = period_days * 1440
        if not 0 <= downtime_minutes <= period or period_days <= 0 or not 0 < target_sla_pct <= 100 or revenue_per_minute_rub < 0:
            raise ValueError("Недопустимые параметры расчёта SLA")
        allowed = period * (100 - target_sla_pct) / 100
        return json.dumps({"availability_pct": round(100 * (1 - downtime_minutes / period), 6),
                           "allowed_minutes": round(allowed, 6), "consumed_minutes": downtime_minutes,
                           "remaining_minutes": round(allowed - downtime_minutes, 6),
                           "breach": downtime_minutes > allowed + 1e-9,
                           "estimated_impact_rub": round(downtime_minutes * revenue_per_minute_rub, 2)})

    @tool
    def create_incident_ticket(title: str, service: str, severity: str, summary: str, runbook_ref: str = "") -> str:
        """Create an actual incident tracker ticket ONLY when explicitly requested.
        severity must be SEV-1, SEV-2, SEV-3 or SEV-4. Returns ID and escalation."""
        return json.dumps(incidents_db.create_incident(title, service, severity, summary, runbook_ref), ensure_ascii=False)

    return [search_knowledge_base, query_incidents_db, calculate_sla_metrics, create_incident_ticket]
