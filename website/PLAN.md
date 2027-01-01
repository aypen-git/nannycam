# Nannycam: website and distribution plan

31 December 2026. Nothing has been deployed, bought, pushed or published.

## The decision

**Put the website online. Do not put the camera tool online.** Parents download it from GitHub and run it on their own computer.

| Option | Child's video | Cost to us | Misuse risk | Ease for a parent | Verdict |
|---|---|---|---|---|---|
| Web app, our servers do the work | Uploaded to us | Grows with every camera, all day | High: we would hold other people's children on video | Easiest | No |
| Web app, runs inside the browser tab | Stays on the device | Near zero | Low | Easy, but the tab must stay open and awake, home network cameras do not work, and the alert logic must be rewritten | Not as the product |
| Download and run at home | Stays at home | Near zero | Low | Hardest today | **Yes** |

Making the download easier, in steps:

1. **Now:** three typed commands, or Docker.
2. **Next (a few days of work):** a GitHub Release zip with a double-click starter, so no `git` and no Git LFS. Mac will warn about an unsigned file.
3. **Later, if people sign up:** a signed Mac app (Apple developer account, about US$99 a year) and a Windows version.

**Worth building after launch:** a "Check my room" page. A parent gives it a photo from their camera's position and the model runs inside their own browser, so nothing is uploaded. It answers "does this work in my room?" before they install anything. It publishes the model to anyone, so settle the licence first.

## How Repo Signals (the Star Audit project) did it

Read from its code and notes, and from the live site.

- **UI libraries: none.** Hand-written HTML, CSS and JavaScript. No React, Tailwind or component kit. Its few packages are for the server and visit counting.
- **Look:** all colours named in one block (Sanzo Wada combination 340), Geist and Geist Mono fonts served by the site, hand-drawn SVG icons, light and dark themes.
- **Process:** several throwaway mock-ups first, one picked, then a written plan, then the build.
- **Logo:** a detailed AI-generated illustration (light and dark versions). It is too fine for a browser tab, so a separate simple SVG icon is used there.
- **Hosting:** Cloudflare Workers serving the files, custom domain on `benchmarkeverything.com` (Cloudflare makes the DNS record and certificate), updates from GitHub after tests pass.
- **Data:** Supabase for the database, PostHog for visit counts. Secrets are stored in Cloudflare, not in the code.
- **HostHub:** not used. Its session confirms this, and I have read it as PostHog; correct me if not.
- **UI ideas:** its session says you pointed it to [uiarc](https://github.com/kuratlielia/uiarc), a component library. Repo Signals itself does not install it; our site does.
- **Its own advice:** keep the logo simple enough for a browser tab, add a link preview image from the start, claim only what the site can back up, and keep Nannycam's Cloudflare and other accounts separate.

## What we share with Repo Signals, and what differs

Same: Geist font, light and dark, Cloudflare Workers, a simple hand-written SVG for the tab icon, limits stated openly. No code copied (theirs is AGPL).

Different: Cloudflare D1 instead of Supabase (one small table of emails), no analytics (the site promises no tracking), and UI libraries as above.

## The website (`site/`): it sells the promise

Your direction (31 December): the site shows the product as it will be, so that distribution can run while the work goes on.

- **Headline:** "Know when your child needs you."
- **Promises:** left alone; crying and nobody came; rough handling flagged for you to judge; works with your own camera; video stays home.
- **One action:** join early access. There are no install steps.
- **The label that stays:** "Coming soon". Parents must not think they are protected by something that is not there yet. Do not add invented accuracy figures, reviews or user counts.

| Promise | Today |
|---|---|
| Left alone | Works, weak at night and with a small child in the picture |
| Crying, no adult | Works on test recordings, not tried against speech or TV |
| Rough handling | Research code only, not switched on, not validated |
| Own camera | Webcam or RTSP camera |

**When you share it**, say "we are building this, join early access". Do not post it as something people can use now, and do not say it detects abuse.

**Product Hunt:** it is meant for things people can use. A page with only an email form fits their "coming soon" kind of listing poorly or not at all, so use these days to collect emails on X, Instagram, YouTube and parent groups, and launch when there is something to try. Check Product Hunt's current rules before 7 January.

The earlier page, with current numbers and install steps, is kept in `site/today/`.

**A decision for you:** the clip shows a real, identifiable child from a public-domain CDC video. That settles copyright, not the family's wishes. Keep it on a public promotional page, or replace it?

## Fix before people can try it

The website no longer depends on items 1 to 3, because it has no install steps.

1. **The install steps fail today.** GitHub `main` has no `start.sh`. The `launch-prep` branch must be merged and pushed, which also publishes Ayush's 14 unmerged commits.
2. **A busy launch could break downloads.** The models sit in Git LFS. GitHub's free plan includes 10 GiB of downloads a month, and each clone takes about 52 MB, so roughly 190 clones. The app needs only one 5.6 MB model. Move that one out of LFS and drop the rest from the download.
3. **No licence.** Nobody may legally reuse the code, and the detector library (Ultralytics) is AGPL-3.0. AGPL-3.0 for the repo is the simple choice if it stays free. Ayush decides. This is not legal advice.
4. **Launch it as a beta.** The detector is weak at night and when the child is small in the picture.
5. **Same day as Repo Signals.** Repo Signals is booked on Product Hunt for 7 January. Two launches on one day split your time and your contacts.
6. **The repo is public.** `aypen-git/nannycam` is visible to anyone now, though it was described to me as private.
7. `nannycam/website/` holds an older landing page. Keep one, so remove that one.

## Needs your (and Ayush's) OK

| Item | Cost |
|---|---|
| Deploy the site to Cloudflare and create the D1 database | Free plan |
| Keep the clip of a real child on the public site | None |
| Address: `nannycam.benchmarkeverything.com` (yours), or Ayush's own domain | Free, or about US$10–15 a year |
| Push and merge `launch-prep` | None |
| Move the model out of Git LFS | None |
| Choose a licence | None |
| Publish a GitHub Release with a double-click starter | None |
| Apple developer account for a signed app (later) | About US$99 a year |
| Product Hunt date, and any posts on X, Instagram or YouTube | None |
| A contact address for "remove my email" requests | None |

The site promises "reply to that email to have it removed", so whoever sends the announcement must send it from an address that can be replied to.
