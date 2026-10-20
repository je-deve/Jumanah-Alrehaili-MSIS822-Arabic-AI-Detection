# Update the existing GitHub repository from Terminal

Remote repository: https://github.com/je-deve/Jumanah-Alrehaili-MSIS822-Arabic-AI-Detection

Only proceed after the project runs locally. Git must already be installed (`git --version`). GitHub access is required for private repositories.

Open Terminal and **change to the parent folder that contains this extracted project folder**. Example if you extracted into `~/Documents/MSIS822_SRC`:

```bash
cd ~/Documents/MSIS822_SRC

git clone https://github.com/je-deve/Jumanah-Alrehaili-MSIS822-Arabic-AI-Detection.git github-existing

rsync -av \
  --exclude='.git/' --exclude='.venv/' --exclude='__pycache__/' \
  --exclude='.pytest_cache/' --exclude='.ipynb_checkpoints/' \
  Jumanah-Alrehaili-MSIS822-Arabic-AI-Detection-main/ github-existing/

cd github-existing

# Remove files from the older code structure.
git rm -f --ignore-unmatch main.py run_project.sh
rm -rf data/raw/arabic-generated-abstracts/by_polishing
rm -rf data/raw/arabic-generated-abstracts/from_title
rm -f data/raw/arabic-generated-abstracts/dataset_dict.json
rm -f data/processed/phase1_labeled_dataset.parquet

git status
```

Review the files listed by `git status`. If they look right:

```bash
git add -A
git diff --cached --stat
git commit -m "Complete Phase 1 and Phase 2 in src"
git push origin HEAD
```

Do not use `git init`, `git push --force`, or `rsync --delete`. If `git clone` returns `Repository not found`, confirm the repository URL and your GitHub access before proceeding.

Reference: https://docs.github.com/en/get-started/using-git/pushing-commits-to-a-remote-repository
