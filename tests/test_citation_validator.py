import pytest

from app.generation.citation_validator import CitationValidator, parse_citations

EVIDENCE = {
    1: "Scaled dot-product attention divides query-key scores by the square root of the key dimension.",
    2: "Dropout randomly zeroes activations during training to reduce overfitting.",
}


def test_parse_citations_handles_lists():
    assert parse_citations("a [1] b [2, 3] c [1]") == [1, 2, 3, 1]


def test_valid_answer_passes():
    answer = (
        "Attention scores are divided by the square root of the key dimension [1]. "
        "Dropout zeroes activations during training to reduce overfitting [2]."
    )
    check = CitationValidator().validate(answer, EVIDENCE)
    assert check.is_valid
    assert check.cited_numbers == (1, 2)
    assert check.coverage == 1.0


def test_marker_in_its_own_fragment_is_attached():
    answer = "Attention scores are divided by the square root of the key dimension. [1]"
    assert CitationValidator().validate(answer, EVIDENCE).is_valid


def test_unknown_citations_are_removed():
    answer = "Attention scores are divided by the square root of the key dimension [1, 7]. Extra claim here [9]."
    check = CitationValidator(min_citation_coverage=0.5).validate(answer, EVIDENCE)
    assert "[7]" not in check.answer_text and "[9]" not in check.answer_text
    assert "[1]" in check.answer_text
    assert set(check.invalid_numbers) == {7, 9}


def test_uncited_answer_is_rejected():
    check = CitationValidator().validate("Attention divides scores by a square root of something.", EVIDENCE)
    assert not check.is_valid
    assert "did not cite" in check.reason


def test_citation_that_does_not_support_the_claim_is_rejected():
    answer = "The Eiffel Tower is located in Paris, France [1]. Napoleon was crowned emperor in 1804 [2]."
    check = CitationValidator().validate(answer, EVIDENCE)
    assert not check.is_valid
    assert check.supported_count == 0
    assert len(check.unsupported_sentences) == 2


def test_insufficient_marker_means_abstain():
    check = CitationValidator().validate("INSUFFICIENT_EVIDENCE", EVIDENCE)
    assert not check.is_valid


def test_bad_arguments():
    with pytest.raises(ValueError):
        CitationValidator(min_citation_coverage=2)
    with pytest.raises(ValueError):
        CitationValidator().validate("x", {})


def test_marker_after_the_full_stop_belongs_to_the_previous_sentence():
    answer = (
        "Attention scores are divided by the square root of the key dimension. [1] "
        "Dropout zeroes activations during training to reduce overfitting. [2]"
    )
    check = CitationValidator(min_citation_coverage=1.0).validate(answer, EVIDENCE)
    assert check.is_valid and check.supported_count == 2
