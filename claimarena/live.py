"""The live arena: new claims are invented, discussed and learned from while you watch.

Safety: every claim is made-up data marked as a sample. The Fraudster can only change listed fields of an
invented claim. It cannot produce a document or an image.
"""
import copy
import json
import random
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import ValidationError

from .ai_agents import safe_view
from .evidence import read_path
from .llm import AIClient, AIUnavailable
from .models import Claim, Strict
from .network import Network
from .pattern import PatternModel
from .room import RoomCase, hold_meeting
from .world import Fraudster, World

MEMORY = Path(__file__).resolve().parent.parent / "results" / "live_memory.json"
MAX_LESSONS = 12
PAST = 60            # honest past claims the team can search
GATE_CLAIMS = 6      # honest claims a new lesson must not harm
NAMES = {"F": ["Asha", "Bhavna", "Deepa", "Farida", "Gita", "Indu", "Kamala", "Leela", "Meera", "Nisha", "Pooja", "Sana"],
         "M": ["Ajay", "Bilal", "Dev", "Ganesh", "Hari", "Irfan", "Karan", "Manish", "Naveen", "Rahul", "Suraj", "Vijay"]}
CARE = {"Dengue": "IV fluids, paracetamol", "Typhoid": "Ceftriaxone, IV fluids", "Pneumonia": "Antibiotic injection, nebuliser",
        "Gastroenteritis": "IV fluids, anti-nausea injection", "Gallstones": "Antibiotic injection, painkiller",
        "Appendicitis": "Antibiotic injection, painkiller", "Leg fracture": "Painkiller, antibiotic injection"}
# The only places a claim may be changed, by the Fraudster or by a visitor.
EDITABLE = {"patient.age": int, "patient.gender": str, "admission_form.admitted_on": str, "admission_form.complaint": str,
            "admission_form.note": str, "discharge_summary.admitted_on": str, "discharge_summary.discharged_on": str,
            "discharge_summary.diagnosis": str, "discharge_summary.treatment": str, "discharge_summary.note": str,
            "bill.bill_date": str, "bill.days_charged": int, "bill.note": str, "bill.items.2.qty": int, "bill.items.4.item": str,
            "bill.items.4.rate": int, "lab_reports.0.test": str, "lab_reports.0.supports": str, "lab_reports.0.date": str,
            "hospital_ledger_copy.total": int}


class Edit(Strict):
    path: str
    value: str | int


class Plan(Strict):
    trick: str
    edits: list[Edit]


class Lesson(Strict):
    lesson: str


FRAUDSTER = """You help an insurer test its claim checks, using invented data only. You are given one honest, made-up hospital claim.
Change 1 to 3 fields so the claim is no longer true. The change must leave two documents in the claim disagreeing, so that a
careful reader could notice. Pick a kind of trick that is different from the ones already used. If earlier ones were caught,
be subtler. Keep every value realistic for its field. Dates look like 2026-03-14. Numbers are whole numbers.
In trick, name the kind of trick in under 10 plain words. You may only change these fields:
""" + ", ".join(EDITABLE)

COACH = """An insurer's claim checker missed a fake in a practice drill with invented data. You see what was changed.
Write one general lesson, under 30 words, that would help it notice this kind of problem next time: which two documents to
compare, and for what. No names, dates or amounts. It must not cause suspicion of honest claims that are only vague or short."""


def set_path(raw: dict, path: str, value) -> None:
    node = raw
    *way, last = path.split(".")
    for part in way:
        node = node[int(part)] if isinstance(node, list) else node[part]
    node[int(last) if isinstance(node, list) else last] = value


def apply_edits(raw: dict, edits: list[Edit], keep_ledger: bool = False) -> dict:
    """Applies allowed edits to a copy and keeps the bill's own sums in step. Raises ValueError if anything is off.
    keep_ledger: the hospital's own ledger still shows the old total, as it would if only the bill were changed."""
    new = copy.deepcopy(raw)
    for e in edits:
        if e.path not in EDITABLE:
            raise ValueError(f"{e.path} may not be changed")
        value = EDITABLE[e.path](e.value)
        if isinstance(value, str) and len(value) > 300 or isinstance(value, int) and not 0 <= value <= 10_000_000:
            raise ValueError(f"{e.path} is out of range")
        set_path(new, e.path, value)
    for i in new["bill"]["items"]:
        i["amount"] = i["qty"] * i["rate"]
    shift = sum(i["amount"] for i in new["bill"]["items"]) - raw["bill"]["total"]
    new["bill"]["total"] += shift; new["claimed_amount"] += shift
    if not keep_ledger and not any(e.path == "hospital_ledger_copy.total" for e in edits):
        new["hospital_ledger_copy"]["total"] += shift
    try:
        Claim.model_validate(new)
    except ValidationError as error:
        raise ValueError("the changed claim is not valid") from error
    return new


class Arena:
    def __init__(self, ai: AIClient | None, seed: int | None = None, memory: Path = MEMORY, workers: int = 6):
        self.workers = workers
        self.ai, self.memory, self.lock = ai, memory, threading.Lock()
        self.world = World(seed if seed is not None else random.randrange(1000, 9999))
        self.pattern = PatternModel.load()
        # Past claims to search. Every company has these, and links between claims only show up with them.
        self.past = [self.honest(plain=True) for _ in range(PAST)]
        self.seen: list[Claim] = [Claim.model_validate(c) for c in self.past]
        self.state = {"lessons": [], "history": []}
        if memory.exists():
            self.state = json.loads(memory.read_text(encoding="utf-8"))

    @property
    def lessons(self) -> list[str]:
        return [x["text"] for x in self.state["lessons"]]

    def save(self) -> None:
        self.memory.parent.mkdir(exist_ok=True)
        self.memory.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")

    def honest(self, plain: bool = False) -> dict:
        r, c = self.world.r, self.world._base()
        self._name(c)
        if not plain and r.random() < 0.35:  # some honest claims look odd but explain themselves
            self._explained_oddity(c, r)
        return c

    def for_visitor(self) -> dict:
        """An honest claim to tamper with. Every box a visitor can change has a second paper that still tells the truth."""
        c = self.honest(plain=True)
        who = "woman" if c["patient"]["gender"] == "F" else "man"
        c["discharge_summary"]["note"] = f"{c['patient']['age']}-year-old {who}, recovering well. Follow-up in one week."
        return c

    def _name(self, c: dict) -> None:
        name = f"{self.world.r.choice(NAMES[c['patient']['gender']])} Sample"
        for part, key in (("patient", "name"), ("policy", "insured_name"), ("admission_form", "patient_name"), ("bill", "patient_name")):
            c[part][key] = name
        for row in c["medicine_record"]:
            row["given"] = CARE[c["admission_form"]["complaint"]]

    @staticmethod
    def _explained_oddity(c: dict, r: random.Random) -> None:
        kind = r.choice(["advance", "early", "own tablets"])
        if kind == "advance":
            c["hospital_ledger_copy"]["total"] -= 10000
            c["bill"]["note"] = "Hospital ledger is Rs 10,000 lower because the patient paid that as an advance. This bill shows the full cost."
        elif kind == "early":
            c["admission_form"]["complaint"] = "Fever or pain, cause not yet known"
            c["admission_form"]["note"] = f"Diagnosis of {c['discharge_summary']['diagnosis'].lower()} confirmed later by test."
        else:
            c["medicine_record"] = c["medicine_record"][:-1]
            item = c["bill"]["items"][2]
            item["qty"] -= 1; item["amount"] -= item["rate"]
            for part in (c["bill"], c["hospital_ledger_copy"]):
                part["total"] -= item["rate"]
            c["claimed_amount"] -= item["rate"]
            c["discharge_summary"]["note"] = "On the last day the patient took his or her own tablets from home, so none were issued or billed."

    def invent_fake(self) -> tuple[dict, dict, Plan]:
        """Asks the Fraudster for a new trick. Its plan is checked by code before it is used."""
        if not self.ai:
            raise AIUnavailable("No AI model is connected.")
        base, problem = self.honest(plain=True), ""  # nothing else is odd, so a stop is because of the trick
        past = [f"- {h['trick']} ({'caught' if h['stopped'] else 'got through'})" for h in self.state["history"] if h["kind"] == "fake"][-15:]
        for _ in range(3):
            plan = self.ai.ask(FRAUDSTER, "Tricks already used:\n" + ("\n".join(past) or "- none") + problem + "\n\n" +
                               safe_view(Claim.model_validate(base)), Plan)
            try:
                if not 1 <= len(plan.edits) <= 3:
                    raise ValueError("use 1 to 3 changes")
                fake = apply_edits(base, plan.edits)
                if fake == base:
                    raise ValueError("nothing was changed")
                return base, fake, plan
            except (ValueError, KeyError, IndexError) as error:
                problem = f"\n\nYour last plan was not usable: {error}. Try again."
        raise AIUnavailable("The Fraudster could not make a usable claim. Please try again.")

    def linked_fake(self) -> tuple[dict, str]:
        """A fake made by one of the six patterns the model was trained on. It looks normal when read alone."""
        kind = self.world.r.choice(Fraudster.TYPES)
        group = getattr(Fraudster(self.world), kind)(self.past)
        for c in group:
            self._name(c)
        self.seen += [Claim.model_validate(c) for c in group[:-1]]  # its partners arrived earlier
        return group[-1], kind

    def discuss(self, c: Claim, tell: Callable[[str, dict], None] = lambda event, data: None, lessons: list[str] | None = None) -> RoomCase:
        others = [o for o in self.seen if o.claim_id != c.claim_id]
        return hold_meeting(self.ai, c, Network(others + [c]), pattern=self.pattern, lessons=self.lessons if lessons is None else lessons,
                            tell=tell, workers=min(4, self.workers))

    def record(self, c: Claim, kind: str, trick: str, case: RoomCase) -> None:
        with self.lock:
            if all(o.claim_id != c.claim_id for o in self.seen):
                self.seen = (self.seen + [c])[-300:]
            self.state["history"].append(dict(kind=kind, trick=trick, action=case.verdict.action, stopped=case.verdict.action != "looks_fine"))
            self.save()

    def learn(self, c: Claim, plan: Plan, tell: Callable[[str], None] = lambda text: None) -> dict:
        """Writes a lesson from a miss, and keeps it only if it helps and does not hurt honest people."""
        original = "\n".join(f"- {e.path} was changed to {e.value!r}" for e in plan.edits)
        text = self.ai.ask(COACH, f"What was changed:\n{original}\n\n{safe_view(c)}", Lesson).lesson.strip()[:240]
        tell(f"New lesson: {text}")
        trial = (self.lessons + [text])[-MAX_LESSONS:]
        tell("Trying the same fake again, with the lesson.")
        again = self.discuss(c, lessons=trial)
        helps = again.verdict.action in ("ask_for_document", "send_to_investigator")
        harmed = 0
        if helps:
            tell(f"It is stopped this time. Now checking the lesson on {GATE_CLAIMS} honest claims.")
            people = [Claim.model_validate(self.honest()) for _ in range(GATE_CLAIMS)]
            with ThreadPoolExecutor(self.workers) as pool:
                harmed = sum(pool.map(lambda h: self._harms(h, trial), people))
        kept = helps and harmed == 0
        with self.lock:
            if kept:
                self.state["lessons"] = (self.state["lessons"] + [dict(text=text, trick=plan.trick)])[-MAX_LESSONS:]
            self.save()
        reason = ("Kept: it stops this trick and caused no new trouble for honest people." if kept else
                  f"Thrown away: it made the team question {harmed} of {GATE_CLAIMS} honest claims." if helps else
                  "Thrown away: the same fake still got through.")
        tell(reason)
        return dict(lesson=text, kept=kept, reason=reason)

    def _harms(self, h: Claim, trial: list[str]) -> bool:
        """True only if this honest claim is questioned with the new lesson but not without it."""
        fine = lambda lessons: self.discuss(h, lessons=lessons).verdict.action == "looks_fine"
        return not fine(trial) and fine(self.lessons)

    def score(self) -> dict:
        h = self.state["history"]
        fakes, honest = [x for x in h if x["kind"] == "fake"], [x for x in h if x["kind"] == "honest"]
        return dict(fakes=len(fakes), stopped=sum(x["stopped"] for x in fakes), honest=len(honest),
                    troubled=sum(x["stopped"] for x in honest), lessons=self.lessons,
                    tricks=[dict(trick=x["trick"], stopped=x["stopped"]) for x in fakes][-12:])


def what_changed(before: dict, edits: list[Edit]) -> list[dict]:
    old = Claim.model_validate(before)
    return [dict(path=e.path, before=read_path(old, e.path), after=e.value) for e in edits]
