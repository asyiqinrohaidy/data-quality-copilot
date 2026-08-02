"""
GraphQL API for the Data Quality Copilot, via Strawberry.

Same principle as rest.py: this is a thin schema layer over core.py.
REST and GraphQL are two different query shapes over identical behavior,
not two separate implementations.
"""

import strawberry
from strawberry.fastapi import GraphQLRouter

from core import check_record, retrieve_rule, list_rules


@strawberry.input
class ShipmentRecordInput:
    shipment_id: str
    origin_country: str
    destination_country: str | None
    order_date: str
    delivery_date: str
    weight_kg: float
    quantity: int
    unit_price_usd: float
    total_value_usd: float
    carrier: str
    status: str


@strawberry.type
class RuleMatch:
    rule_ref: str
    title: str
    score: float


@strawberry.type
class RetrieveRuleResult:
    confident: bool
    message: str | None
    matches: list[RuleMatch]


@strawberry.type
class RuleInfo:
    rule_ref: str
    title: str
    source_file: str


@strawberry.type
class Explanation:
    flag_type: str
    source: str
    matched_rule: str | None
    explanation: str


@strawberry.type
class CheckRecordResult:
    record_id: str | None
    issues_found: int
    explanations: list[Explanation]


@strawberry.type
class Query:
    @strawberry.field
    def rules(self) -> list[RuleInfo]:
        return [RuleInfo(**r) for r in list_rules()]

    @strawberry.field
    def retrieve_rule(self, query: str) -> RetrieveRuleResult:
        result = retrieve_rule(query)
        return RetrieveRuleResult(
            confident=result["confident"],
            message=result["message"],
            matches=[RuleMatch(**m) for m in result["matches"]],
        )


@strawberry.type
class Mutation:
    @strawberry.mutation
    def check_record(self, record: ShipmentRecordInput) -> CheckRecordResult:
        record_dict = strawberry.asdict(record)
        result = check_record(record_dict)
        return CheckRecordResult(
            record_id=result["record_id"],
            issues_found=result["issues_found"],
            explanations=[Explanation(**e) for e in result["explanations"]],
        )


schema = strawberry.Schema(query=Query, mutation=Mutation)
graphql_router = GraphQLRouter(schema)
