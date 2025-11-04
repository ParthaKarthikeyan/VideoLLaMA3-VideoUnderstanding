# Pushing to GitHub - Quick Guide

## Step 1: Create a GitHub Repository

1. Go to https://github.com/new
2. Repository name: `VideoLLaMA3-Streamlit` (or any name you prefer)
3. Description: "Streamlit app for video understanding with VideoLLaMA3"
4. Choose **Public** or **Private**
5. **DO NOT** initialize with README, .gitignore, or license (we already have these)
6. Click **Create repository**

## Step 2: Push Your Code

After creating the repository, GitHub will show you the repository URL. Use one of these methods:

### Option A: Use the helper script
```powershell
.\push_to_github.ps1 https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

### Option B: Manual commands
```powershell
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git branch -M main
git push -u origin main
```

## Authentication

If you get authentication errors:
- **HTTPS**: You'll be prompted for username and a Personal Access Token (not password)
  - Create token at: https://github.com/settings/tokens
  - Select `repo` scope
- **SSH**: Use SSH URL instead: `git@github.com:YOUR_USERNAME/YOUR_REPO_NAME.git`

## Need Help?

If you need to create a Personal Access Token:
1. Go to https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Name it (e.g., "VideoLLaMA3")
4. Select `repo` scope
5. Click "Generate token"
6. Copy the token and use it as your password when pushing

