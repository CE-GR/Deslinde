# Deslinde website

The presentation website for [Deslinde](https://github.com/CE-GR/Deslinde), built with React, Vite, and GSAP. It explains the scientific review pipeline with an animated synthetic example, development results, and links to the Python engine.

The homepage includes an accessible, user-controlled 90-second product walkthrough at `public/assets/deslinde-walkthrough.mp4`. The compressed H.264 video is 720p and about 2.8 MB. The Kaggle Writeup media gallery requires videos hosted on YouTube; this Cloudflare Pages copy is for the project website.

**Live website:** https://deslinde-science.pages.dev/

## Local development

```bash
npm ci
npm run dev
```

## Production build

```bash
npm run build
npm run preview
```

## Cloudflare Pages

Build command: `npm run build`. Output directory: `dist`.

```bash
npx wrangler pages deploy dist --project-name deslinde-science --branch main
```

The browser demo uses synthetic data and illustrative pseudocode. Reviewing real papers requires the Python engine linked on the website. Development results are from v16.2 and measure verification coverage, not independently adjudicated scientific accuracy. The layout adapts to desktop and mobile, with reduced-motion support and controls to pause or step through the demonstration.
