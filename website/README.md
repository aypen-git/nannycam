# Nannycam website

**The page sells the product being built, not what the GitHub code does today.** It is marked "coming soon", offers only early access and has no install steps. Keep that label until the features exist. `today/` holds an earlier page that described the current code.

A React page (`src/`) built with Vite, using free [Arc UI](https://uiarc.dev) components copied into `arc/` (MIT, licence in `arc/LICENSE`), plus one small Cloudflare Worker (`worker/index.js`) that saves waitlist emails in a D1 database.

## What is hosted, and why

- **Hosted:** the website, a real test clip with the model's output, use cases, features and a waitlist.
- **Not hosted:** the tool itself. It runs on the user's computer from GitHub or Docker. A web version on servers would mean uploading video of children and paying for the computing. One running inside a browser tab would need the tab awake and could not read a home RTSP camera.
- **Next:** a one-click desktop app, if the waitlist shows people want it. It is not built.

## Run locally

    npm install
    npm run db     # once: creates the local table
    npm run dev    # http://localhost:8787

## Put it online

    npx wrangler login
    npx wrangler d1 create nannycam-waitlist      # paste the id into wrangler.jsonc
    npx wrangler d1 execute nannycam-waitlist --remote --file=schema.sql
    npm run deploy

To use `nannycam.benchmarkeverything.com`, uncomment `routes` in `wrangler.jsonc`.

## Read the waitlist

    npx wrangler d1 execute nannycam-waitlist --remote --command "select * from waitlist"

The signup form allows five tries a minute from one address (`ratelimits` in `wrangler.jsonc`).

## Before launch

1. Push the `launch-prep` work to GitHub `main`. Until then `./start.sh` does not exist there and the install steps fail.
2. Try those steps from a fresh clone, including Git LFS and Docker.
3. Add a licence to the repo, and decide about Ultralytics (AGPL-3.0) if money is ever involved.

## Credits

Fonts: Fraunces and Figtree, SIL Open Font License (see `public/fonts/`). The logo, a grandmother patting a child's head, was hand-written as SVG for this site: `art/logo.svg` (and `src/Logo.jsx`), with a heavier cut in `public/icon.svg` for small sizes. `art/render.sh` redraws `icon-32.png`, `icon-180.png` and `og.png` (needs Chrome on a Mac). Colours: blush, rose and plum, from Sanzo Wada combination 276.

`public/room.mp4` is the CDC video ["1 año - Demuestra miedo en algunas situaciones"](https://commons.wikimedia.org/wiki/File:1_a%C3%B1o_-_Demuestra_miedo_en_algunas_situaciones.webm) (public domain), cropped to remove the caption and logos, the fade in and out trimmed. `public/room.json` is the output of `v7f11_yolo11n_960.pt` on every frame at confidence 0.35.
