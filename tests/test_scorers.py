from evalkit.scorers import multiple_choice, numeric_match


def test_numeric_with_answer_line():
    assert numeric_match("5 + 7 = 12\nAnswer: 12", "some working #### 12")


def test_numeric_with_commas():
    assert numeric_match("Answer: 1,200", "#### 1200")
    assert numeric_match("Answer: 1200", "#### 1,200")


def test_numeric_dollar_and_markdown():
    assert numeric_match("**Answer:** $45", "#### 45")
    assert numeric_match("**Answer: 45**", "#### 45")


def test_numeric_falls_back_to_last_number():
    assert numeric_match("So the total is 18.", "#### 18")


def test_numeric_uses_last_answer_line():
    assert numeric_match("Answer: 10 ... wait, recheck.\nAnswer: 12", "#### 12")


def test_numeric_wrong():
    assert not numeric_match("Answer: 13", "#### 12")
    assert not numeric_match("I don't know", "#### 12")


def test_multiple_choice():
    assert multiple_choice("It must be B.\nAnswer: (B)", "B")
    assert multiple_choice("answer: c", "C")
    assert not multiple_choice("Answer: C", "B")


def test_multiple_choice_word_boundary():
    assert not multiple_choice("Answer: because the force doubles", "B")
    assert not multiple_choice("Answer: Actually it's C", "A")
    assert multiple_choice("Answer: Actually it's C\nAnswer: C", "C")
