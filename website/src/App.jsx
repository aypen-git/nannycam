import { useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { useInView } from "motion/react";
import { HugeiconsIcon } from "@hugeicons/react";
import { Alert02Icon, DoorIcon, GithubIcon, Home01Icon, Moon02Icon, Notification03Icon, Shield01Icon, Camera01Icon, UserCheck01Icon, ViewOffIcon, VolumeHighIcon, ThumbsUpIcon } from "@hugeicons/core-free-icons";
import { Button } from "@/registry/components/button/button";
import { ThemeSwitch } from "@/registry/components/theme-switch/theme-switch";
import { InViewTitle } from "@/registry/components/in-view-title/in-view-title";
import { Input } from "@/registry/components/input/input";
import { Accordion } from "@/registry/components/accordion/accordion";
import RealClip from "./RealClip.jsx";
import { Card } from "@/registry/components/card/card";
import { Badge } from "@/registry/components/badge/badge";
import Logo from "./Logo.jsx";

const REPO = "https://github.com/aypen-git/nannycam";
const LINKS = [["uses", "Use cases"], ["get", "What you get"], ["questions", "Questions"]];
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const go = (id) => document.getElementById(id).scrollIntoView({ behavior: still() ? "auto" : "smooth" });

const STAGES = { first: ["First release", "success"], exploring: ["Exploring", "warning"], later: ["Later idea", "neutral"] };

const USES = [
  { stage: "first", icon: UserCheck01Icon, title: "The sitter steps out", moment: "A call at the door, a minute in the kitchen. The minute gets long.",
    details: "If your child seems to have been alone longer than the time you choose, your phone gets a message with a picture. You look, you call, you decide." },
  { stage: "first", icon: VolumeHighIcon, title: "Crying, and nobody comes", moment: "A short cry is normal. A long one is the one you would want to hear about.",
    details: "With sound turned on, a baby who keeps crying with no adult in view sends you a message. The sound itself is never saved." },
  { stage: "first", icon: ViewOffIcon, title: "The camera goes quiet", moment: "A bumped camera, a dead router. No alert can look exactly like all is well.",
    details: "If the picture stops or freezes for a minute, you are told that nothing is being watched, so silence does not fool you." },
  { stage: "exploring", icon: Alert02Icon, title: "A sudden rough moment", moment: "A hit or a shake. Something happens fast near your child.",
    details: "We are testing whether a sudden movement like this can be flagged for you to look at. It does not work well enough to rely on, so it is not in the first release." },
  { stage: "later", icon: DoorIcon, title: "Too close to the stairs", moment: "Crawling turns into walking faster than anyone expects.",
    details: "An idea: mark a doorway or stairs on the picture and hear about it when your child gets near." },
  { stage: "later", icon: Moon02Icon, title: "Naps and nights", moment: "They are asleep, the door is half closed, and you listen to the silence.",
    details: "Watching a sleeping child in a dim room needs more testing and data before we would offer it." },
  { stage: "later", icon: Home01Icon, title: "A grandparent at home", moment: "The same quiet worry, one generation up.",
    details: "An idea for later: notice when someone who needs company has been on their own for a long time." },
];

const FEATURES = [
  [Notification03Icon, "A message with a picture", "On your phone, when something looks wrong. Not a feed you have to keep watching."],
  [ThumbsUpIcon, "The call is yours", "We show what the camera saw and never decide who did wrong. One tap marks a false alarm."],
  [Shield01Icon, "Video stays home", "It is analysed on your own computer. A picture leaves only inside an alert that you set up."],
  [Camera01Icon, "Your own camera", "Use the webcam or home camera you already have. Nothing new to buy."],
  [ViewOffIcon, "It says when it cannot see", "A camera that drops, freezes or goes dark should not look like a quiet afternoon."],
  [UserCheck01Icon, "Fair to the person there", "A short step out does not ring your phone. The wait is yours to set."],
];

const FAQ = [
  { title: "Is this about catching my nanny?", content: "No. It is about knowing your child is okay. Tell your nanny the camera is there. It is a second pair of eyes on the room, and the judgement stays with you." },
  { title: "Can I use it today?", content: "Not yet. Join early access and we will write when you can try it. The work in progress is public on GitHub." },
  { title: "Does my video leave the house?", content: "No. Video is analysed on your own computer. A picture leaves it only inside an alert that you set up." },
  { title: "Can it miss something?", content: "Yes. It can miss things and raise false alarms. It supports the people caring for your child and never replaces them." },
  { title: "Do I need to tell people they are filmed?", content: "Yes. Tell anyone who works or stays in the room, and check your local law." },
  { title: "What does this website collect?", content: "Only the email you type into the form, and the date. No tracking cookies and no analytics. Reply to our email to have yours removed." },
];

const Glyph = ({ icon }) => <span className="glyph"><HugeiconsIcon icon={icon} size={22} /></span>;

// Content rises into place the first time it is scrolled to.
function Rise({ children, delay = 0, className = "" }) {
  const ref = useRef(null);
  const seen = useInView(ref, { once: true, amount: 0.15 });
  return <div ref={ref} className={`rise ${seen ? "in" : ""} ${className}`} style={{ transitionDelay: `${delay}s` }}>{children}</div>;
}

function Waitlist() {
  const [state, setState] = useState("idle");
  async function submit(event) {
    event.preventDefault();
    const form = event.currentTarget;
    setState("busy");
    try {
      const res = await fetch("/api/waitlist", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ email: form.email.value }) });
      if (!res.ok) throw new Error();
      form.reset();
      setState("done");
    } catch {
      setState("error");
    }
  }
  return (
    <form onSubmit={submit}>
      <Input label="Email" name="email" type="email" required autoComplete="email" placeholder="you@example.com"
        description={state === "done" ? "You are on the list. We will write when you can try it." : "We keep only your email and the date."}
        error={state === "error" ? "That did not save. Please try again later." : undefined} />
      <Button type="submit" loading={state === "busy"}>Get early access</Button>
    </form>
  );
}

export default function App() {
  const [theme, setTheme] = useState(document.documentElement.dataset.theme);

  // The new theme grows out of the button that was pressed.
  function changeTheme(next, _variant, trigger) {
    const apply = () => {
      flushSync(() => setTheme(next));
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("theme", next); } catch {}
    };
    if (!document.startViewTransition || still()) return apply();
    const box = trigger.getBoundingClientRect();
    document.documentElement.style.setProperty("--from-x", `${box.left + box.width / 2}px`);
    document.documentElement.style.setProperty("--from-y", `${box.top + box.height / 2}px`);
    document.startViewTransition(apply);
  }

  return (
    <>
      <header className="bar">
        <div className="wrap">
          <a className="brand" href="#top"><Logo />Nannycam</a>
          <nav aria-label="Sections">{LINKS.map(([id, label]) => <a key={id} href={`#${id}`}>{label}</a>)}</nav>
          <a className="pill icon" href={REPO} aria-label="GitHub"><HugeiconsIcon icon={GithubIcon} size={18} /><span>GitHub</span></a>
          <ThemeSwitch theme={theme} onThemeChange={changeTheme} iconOnly label="Switch light or dark" />
          <span className="cta"><Button onClick={() => go("access")}>Get early access</Button></span>
        </div>
      </header>

      <main>
        <section className="wrap" id="top">
          <div className="hero">
            <p className="soon">Coming soon · Early access open</p>
            <h1>You trust your nanny.<em>You still wonder.</em></h1>
            <p className="lead">That small worry in the middle of a meeting is not distrust. It is love. Nannycam watches the room through a camera you already have and messages your phone when something looks wrong, so you can check, call and decide.</p>
            <div className="row center">
              <Button size="lg" onClick={() => go("access")}>Get early access</Button>
              <Button size="lg" variant="secondary" onClick={() => go("uses")}>See what it does</Button>
            </div>
            <div className="stage">
              <RealClip />
              <aside className="notice" aria-label="Example alert">
                <img src="/room.jpg" alt="" />
                <div><small>Nannycam · later · example</small><b>Your child may be alone</b>No adult seen for 3 minutes.</div>
              </aside>
            </div>
          </div>
          <p className="note">In development. It helps you and the people you trust, and never replaces them.</p>
        </section>

        <section className="wrap" id="uses">
          <InViewTitle text="The moments you wonder about" variant="word" />
          <p className="lead">You cannot be in the room all day. These are the moments Nannycam is being built for. Open one to see what happens.</p>
          {[["In the first release", (u) => u.stage === "first", "three"], ["Where we want to go next", (u) => u.stage !== "first", "four"]].map(([heading, pick, cols]) => (
            <div key={heading}>
              <h3 className="group">{heading}</h3>
              <div className={`uses ${cols}`}>
                {USES.filter(pick).map((u, i) => (
                  <Rise key={u.title} delay={i * 0.07} className={u.stage}>
                    <Card title={u.title} description={u.moment} avatar={<HugeiconsIcon icon={u.icon} size={18} />}
                      meta={<Badge tone={STAGES[u.stage][1]} dot>{STAGES[u.stage][0]}</Badge>}
                      action={<span className="more" aria-hidden="true">+</span>}
                      details={<p>{u.details}</p>} />
                  </Rise>
                ))}
              </div>
            </div>
          ))}
        </section>

        <section className="wrap" id="get">
          <InViewTitle text="What you get" variant="word" />
          <p className="lead">Less guessing during the day, and the facts in front of you when it matters.</p>
          <div className="features">
            {FEATURES.map(([icon, title, text], i) => (
              <Rise key={title} delay={(i % 3) * 0.07} className="card lift"><Glyph icon={icon} /><h3>{title}</h3><p>{text}</p></Rise>
            ))}
          </div>
        </section>

        <section className="wrap" id="access">
          <Rise className="card band">
            <div><h2>Go to work with one worry less</h2><p>Leave your email. We will write when your place is ready.</p></div>
            <Waitlist />
          </Rise>
        </section>

        <section className="wrap faq" id="questions">
          <InViewTitle text="Questions" variant="word" />
          <Accordion items={FAQ} size="lg" />
        </section>
      </main>

      <footer className="wrap">
        <span className="row"><Logo size={32} />Nannycam helps you look after them. It does not replace anyone.</span>
        <a className="pill" href={REPO}><HugeiconsIcon icon={GithubIcon} size={18} />GitHub</a>
        <small>Built with <a href="https://uiarc.dev">Arc UI</a> (MIT), Fraunces and Figtree (OFL).</small>
      </footer>
    </>
  );
}
