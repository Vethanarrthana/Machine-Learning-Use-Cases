import contextlib
import io
import os

import data_cleaner as dc


def capture(func, *args):
    """Run func and return (result, printed_text)."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = func(*args)
    return result, buffer.getvalue()


def test_timer_decorator():
    @dc.timer
    def add(a, b):
        return a + b

    result, output = capture(add, 2, 3)
    assert result == 5
    assert "[timer] add took" in output


def test_log_call_decorator():
    @dc.log_call
    def make_list(n):
        return list(range(n))

    result, output = capture(make_list, 4)
    assert result == [0, 1, 2, 3]
    assert "make_list(4)" in output and "result size: 4" in output


def test_missing_file_error():
    try:
        dc.load_csv("no_such_file.csv")
        assert False, "should have raised DataCleaningError"
    except dc.DataCleaningError as error:
        assert "File not found" in str(error)


def test_empty_file_error():
    open("empty_test.csv", "w").close()
    try:
        dc.load_csv("empty_test.csv")
        assert False, "should have raised DataCleaningError"
    except dc.DataCleaningError as error:
        assert "empty" in str(error)
    finally:
        os.remove("empty_test.csv")


def test_bad_values_error():
    import pandas as pd
    data = pd.DataFrame({"age": ["x", "y"], "salary": [1, 2]})
    try:
        dc.fix_numbers(data, ["age"])
        assert False, "should have raised DataCleaningError"
    except dc.DataCleaningError as error:
        assert "no valid numbers" in str(error)


def test_run_prints_message_instead_of_crashing():
    result, output = capture(dc.run, "no_such_file.csv")
    assert result is None
    assert "Could not clean the file" in output


def test_full_pipeline():
    path = dc.create_sample_csv("test_sample.csv")
    (clean, report), _ = capture(dc.clean_data, dc.load_csv(path))
    assert report["rows_loaded"] == 11
    assert report["bad_rows_removed"] == 3
    assert report["duplicates_removed"] == 1
    assert len(clean) == 7
    assert not clean.isna().any().any()
    os.remove(path)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASSED  {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
