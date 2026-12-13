from pydantic import AliasChoices, BaseModel, Field, model_validator


class BenchmarkCase(BaseModel):
    """Единый контракт данных для кейсов оценки (Made With ML: Data Contract)."""

    id: str = Field(..., min_length=2)
    title: str = Field(
        ...,
        min_length=2,
        validation_alias=AliasChoices("title", "domain"),
    )
    prompt: str = Field(..., min_length=5)
    profile: str = Field(default="general")
    reference: str | None = Field(default=None)
    rubric: str | None = Field(default=None)
    must_include: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("must_include", "expected_keywords"),
    )
    must_not_include: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("must_not_include", "forbidden_keywords"),
    )

    @model_validator(mode="after")
    def check_no_contradictory_keywords(self) -> "BenchmarkCase":
        overlap = set(self.must_include) & set(self.must_not_include)
        if overlap:
            raise ValueError(
                f"Противоречие в кейсе {self.id}: слова {overlap} одновременно в must_include и must_not_include"
            )
        return self
