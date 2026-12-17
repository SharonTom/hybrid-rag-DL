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


EVIDENCE_TRANSFORMER = {
    1: "The transformer uses multi-head self attention with scaled dot product attention over queries keys and values."
}


def test_partial_answer_with_not_covered_line_is_accepted():
    answer = (
        "The transformer uses multi-head self attention [1].\n"
        "Not covered: the evidence does not say how many encoder layers are used or what training data was used."
    )
    check = CitationValidator(0.6, 0.2).validate(answer, EVIDENCE_TRANSFORMER)
    assert check.is_valid
    assert check.claim_count == 1
    assert "Not covered:" in check.answer_text


def test_not_covered_sentence_inline_is_also_skipped():
    answer = "The transformer uses multi-head self attention [1]. Not covered: the number of encoder layers is not given."
    assert CitationValidator(0.6, 0.2).validate(answer, EVIDENCE_TRANSFORMER).is_valid


def test_uncited_claims_outside_the_not_covered_line_still_count():
    answer = (
        "The transformer uses multi-head self attention [1]. "
        "It was trained on eight GPUs for three days. "
        "It reached state of the art translation quality."
    )
    check = CitationValidator(0.6, 0.2).validate(answer, EVIDENCE_TRANSFORMER)
    assert not check.is_valid


def test_split_sentences_keeps_initials_and_abbreviations_together():
    from app.generation.citation_validator import split_sentences

    text = ("HCA operated 182 hospitals [1]. HCA was founded by Thomas F. Frist Sr., "
            "Thomas F. Frist Jr., and Jack C. Massey [2]. See e.g. the annual report. Done!")
    assert split_sentences(text) == [
        "HCA operated 182 hospitals [1].",
        "HCA was founded by Thomas F. Frist Sr., Thomas F. Frist Jr., and Jack C. Massey [2].",
        "See e.g. the annual report.",
        "Done!",
    ]


def test_names_with_initials_do_not_create_uncited_fragments():
    evidence = {
        1: "At December 31, 2022 HCA operated 182 hospitals.",
        2: "Founders Thomas F. Frist Sr. Thomas F. Frist Jr. Jack C. Massey founded HCA in 1968.",
    }
    answer = ("At December 31, 2022, HCA Healthcare operated 182 hospitals [1]. HCA was founded by "
              "Thomas F. Frist Sr., Thomas F. Frist Jr., and Jack C. Massey [2].")
    check = CitationValidator().validate(answer, evidence)
    assert check.is_valid
    assert check.claim_count == 2 and check.supported_count == 2
