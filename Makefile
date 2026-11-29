.PHONY: check demo
check:
	python -m pytest tests -q
	python -m nile_eval.demo
demo:
	python -m nile_eval.demo
