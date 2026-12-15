# Contributing to nowcast-midas

## 1. Set up your fork

Fork the repository on GitHub, then clone your fork:

```bash
git clone https://github.com/<your-github-user>/nowcast-midas.git
cd nowcast-midas
```

Git names your fork `origin`; this command names the main repository `upstream`, so you can fetch updates from it:

```bash
git remote add upstream https://github.com/bank-of-england/nowcast-midas.git
```

Install the package with dev dependencies in editable mode:
```bash
pip install -e ".[dev]"
```

Install the pre-commit hooks:
```bash
pre-commit install
pre-commit install --hook-type commit-msg
```

The hooks make sure everything is OK:

- Conventional Commit message checks for Release Please
- Ruff linting, with automatic fixes where possible
- Ruff formatting
- API documentation generation in `docs/api.md`
- Repository-wide NumPy docstring checks with `pydoclint --style=numpy .`
- A Zensical documentation build
- The full pytest suite

To run the same checks without making a commit:

```bash
pre-commit run --all-files
```

When the public API changes, update their exports and docstrings too; that part cannot be done automatically for you. What the hooks do is generating the doc and the `docs/api.md` from the export and docstrings.

## 2. Code

Start each change on a fresh branch from `upstream/main`.

Branch names such as `feature/<issue>`, `fix/<issue>`, and `docs/<topic>` make the work easy to spot. For commit subjects, the project uses [Conventional Commits](https://www.conventionalcommits.org/): `fix:`, `feat:`,
`deps:`, `docs:`, and `chore:` are the usual choices. Release Please later turns these into the changelog, so it's important to follow this approach.

Here is a typical start:

```bash
git fetch upstream
git switch -c fix/123-short-description upstream/main
```

When the change feels ready, add or update its tests and run:

```bash
pre-commit run --all-files
```

After committing the changes, push the branch to your fork:

```bash
git push -u origin fix/123-short-description
```

Open a PR to `upstream/main` with a Conventional Commit title. Maintainers squash topic PRs after review.

## 3. Submit a pull request

Opening a PR to `main` starts two workflows:

* package-quality: essentially the pre-commit hooks plus checking that the package build is clean.
* ecosystem: Checks that the code changes do not break compatibility with the OPERA ecosystem packages.

Package quality must pass before the PR can merge into `main`. The ecosystem check is optional.

## 4. How changes reach a release

After changes merge into `main`, Release Please opens or updates the release PR with the version and `CHANGELOG.md` updates. To override the default patch bump, include `Release-As: x.y.z` in a commit footer that reaches `main`.

The publication of the new GitHub Release starts two other workflows:
* (1) publish-pypi: Publish the package version to PyPI.
* (2) Doc deployment: Deploys the updated documentation.

### It's not finished!

If the publication to PyPI is successful, the publish-pypi workflow will trigger yet another workflow:
* update-ecosystem: PR to the main in the opera-eco repo with the new package version, the opera-eco checks are successful the PR merges automatically and Release Please will publish a new version of the opera-eco package.

### The whole workflow

```text
------ Installation
-> fork the repository
-> clone your fork
-> add the main repository as upstream
-> pip install -e ".[dev]"
-> pre-commit install

------ Development
-> branch from upstream/main
-> develop and test

------ PR to main
-> push the branch to your fork
-> open a PR from your fork to main
-> package-quality and ecosystem run
-> review and squash the topic PR into main

------ Automated release and publication
-> Release Please opens a version and changelog PR
-> package-quality passes
-> Release Please PR auto-merges
-> GitHub creates the version tag and release
-> documentation deploys to GitHub Pages
-> publish-pypi publishes the package
-> update-ecosystem starts
-> update-ecosystem opens a PR in opera-eco
-> opera-eco runs its own package-quality workflow
-> auto-merge waits for that workflow
-> opera-eco updates its nowcast-midas pin
```

### Workflow summaries

- **Package quality** requires a Conventional Commit title for the PR and a Conventional Commit message for each non-merge commit. Editing the PR title reruns the check. It also checks code and documentation and runs tests against the built wheel with branch coverage. Open the run's **Summary** page in GitHub Actions to see coverage by file and the overall percentage.
- **Ecosystem** runs the OPERA ecosystem contract and pipeline tests for pull requests to `main`, except Release Please pull requests.
- **Release Please** runs after changes reach `main`, then opens or updates the release pull request and enables auto-merge when appropriate.
- **Publish to PyPI** builds and publishes the package after a release, then starts the ecosystem pin update.
- **Deploy documentation** builds and deploys the documentation to GitHub Pages after a release.
- **Update opera-eco pin** updates the pinned package version and generated APIs, then opens or updates an auto-merged pull request in `opera-eco`.
