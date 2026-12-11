"""The results of test runs as files, and the site that shows them.

`model` is what a run holds, `pytest_plugin` writes a run for a pytest session, and `site`
builds static pages from runs. The command builds the site:

    python -m stuntllm.results site runs/ --out site/results

Nothing here is needed to serve the mock, and nothing of the server is imported here.
"""
