# Kaggle publishing

This directory contains independently runnable, AI-assisted notebooks intended for the Kaggle profile [maryamali2965](https://www.kaggle.com/maryamali2965).

## Retrieval benchmark notebook

[TF-IDF vs BM25 Retrieval](tf-idf-vs-bm25-retrieval/tf-idf-vs-bm25-retrieval.ipynb) now compares four models: TF-IDF, BM25, corpus-trained distributional retrieval and hybrid reciprocal rank fusion. It embeds tested project code, two disjoint synthetic evaluation fixtures (76 documents and 56 queries total), and paired bootstrap diagnostics. The data is illustrative, not independently annotated. The notebook uses only the Python standard library and requires no GPU, private data, or internet access. Regenerate it with `python scripts/build_retrieval_notebook.py`; verify synchronization with `python scripts/build_retrieval_notebook.py --check`.

## Enable publishing

1. In the Kaggle account, generate an API token at https://www.kaggle.com/settings/api.
2. In this GitHub repository, open **Settings > Secrets and variables > Actions > New repository secret**. Name the secret `KAGGLE_API_TOKEN` and paste the token into its value. Never commit or share the token.
3. Review and merge the publishing workflow to the main branch.
4. Open the **Actions** tab, choose **Publish Kaggle notebooks**, and click **Run workflow** on the main branch for the first upload.
5. Confirm the run succeeded and check the notebook's remote execution status in Kaggle.

The workflow runs on Wednesdays at 04:17 UTC and skips folders unchanged since its last successful run. Scheduled publishing uses only the reviewed default branch. The token is exposed only to the upload step, never to the notebook validation step.

## Adding future notebooks

Create a folder under `kaggle/` with a `kernel-metadata.json` pointing to its notebook, using the target account and matching folder slug. Include clear data provenance, reproducible evaluation, limitations, and licensing. Keep the current validation code cells self-contained and standard-library-only unless the workflow is deliberately updated with reviewed pinned dependencies. Submit changes via a pull request. The scheduled workflow will validate and submit changed notebooks after they are merged.

To run the same local checks, from the repository root:

```sh
python scripts/validate_kaggle_notebooks.py
```

This validation executes code cells as ordinary Python, not a full Jupyter kernel. The workflow submission does not prove that remote Kaggle execution succeeded; check it after uploading. In a multi-notebook batch, an upload failure can cause earlier successful submissions to be repeated when retrying. Avoid manually editing the same notebook on Kaggle while using the GitHub source-of-truth workflow.
