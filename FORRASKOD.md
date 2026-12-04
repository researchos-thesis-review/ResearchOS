# ResearchOS: forráskód-áttekintő

Az eredeti mappaszerkezet a [ResearchOS-review.zip](./ResearchOS-review.zip) csomagban található. A másolat nem tartalmazza a PDF-et vagy a bemeneti Excel-adatfájlt.

## .gitignore

```text
.env
__pycache__/
*.pyc
.vscode/
```

## agents/__init__.py

```python

```

## agents/research_agent.py

```python
import re
import time
import unicodedata
from datetime import datetime

from core.gemini_client import GeminiClient
from core.prompt_manager import PromptManager
from core.prompt_registry import PromptRegistry

from memory.memory_manager import MemoryManager
from knowledge.knowledge_manager import KnowledgeManager
from knowledge.knowledge_loader import KnowledgeLoader

from documents.retrieval import Retriever


# Ennyi karakternyi dokumentumrészletet kap a modell egy kérdéshez
# (a Beállítások oldalon állítható).
DEFAULT_SEARCH_CHAR_BUDGET = 60000

# Összefoglalóhoz és fogalomtárhoz ekkora mintát veszünk a dokumentumokból
# (a Beállítások oldalon állítható).
DEFAULT_OVERVIEW_CHAR_BUDGET = 120000

# Gyakorlatilag csak a karakterkeret korlátoz, nem a darabszám.
MAX_CHUNKS = 200

DETAIL_NOTES = {
    "Tömör": (
        "A választ tartsd tömören: néhány mondat vagy rövid felsorolás, "
        "csak a lényeggel.\n\n"
    ),
    "Részletes": (
        "A választ fejtsd ki részletesen: strukturáltan (bekezdésekben vagy "
        "felsorolásban), a dokumentumokból vett konkrét megállapításokkal, "
        "adatokkal és példákkal. Ez a kérés felülírja a tömörségre "
        "vonatkozó általános utasítást.\n\n"
    ),
}


EXPAND_PROMPT = (
    "Az alábbi kérdéshez adj 8-12 keresőkulcsszót egy dokumentumkereső "
    "számára. A szavakat add meg MAGYARUL ÉS ANGOLUL is (a fontos "
    "szakkifejezések, szinonimák és rokon fogalmak), ragozatlan alakban. "
    "Csak a szavakat add vissza, vesszővel elválasztva, bevezető, "
    "magyarázat és számozás nélkül.\n\nKérdés: "
)

MAX_EXPANSION_CHARS = 300


# Általános (nem névszerű) szavak, amelyek nem alkalmasak dokumentum azonosítására.
GENERIC_NAME_WORDS = {
    "physical", "security", "assessment", "risk", "artificial",
    "intelligence", "analysis", "predictive", "modern",
}


def _normalize(text):
    """Kisbetűs, ékezet nélküli alak (Horváth -> horvath)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())

    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def detect_documents(question, names):
    """A kérdésben név szerint említett dokumentumok.

    A fájlnév nagybetűvel kezdődő, legalább 5 betűs szavait (pl. Horvath,
    Zerphy, Diplomamunka) hasonlítja a kérdés szavaihoz (ragozást tűrve).
    Csak olyan szó számít, amely egyetlen dokumentum nevében szerepel
    (a "(1)" jelű másolatok ugyanannak a dokumentumnak számítanak).
    """
    def key_of(name):
        return re.sub(r"\s*\(\d+\)$", "", name.rsplit(".", 1)[0])

    name_tokens = {}
    token_owners = {}

    for name in names:
        key = key_of(name)
        tokens = set()

        for word in re.findall(r"[^\W_]+", key):
            if word[:1].isupper() and len(word) >= 5:
                token = _normalize(word)

                if token not in GENERIC_NAME_WORDS:
                    tokens.add(token)

        name_tokens[name] = tokens

        for word in re.findall(r"[^\W_]+", key):
            token_owners.setdefault(_normalize(word), set()).add(key)

    question_words = re.findall(r"[^\W_]+", _normalize(question))

    found = []

    for name, tokens in name_tokens.items():
        unique = [t for t in tokens if len(token_owners.get(t, ())) == 1]

        if any(q.startswith(t) for t in unique for q in question_words):
            found.append(name)

    return found


class ResearchAgent:

    def __init__(self):
        self.ai = GeminiClient()

        prompt = PromptRegistry.default()

        self.system_prompt = PromptManager.load(prompt.file)

        self.memory = MemoryManager()

        self.knowledge = KnowledgeManager()

        loader = KnowledgeLoader(self.knowledge)
        loader.load_default()

        # {fájlnév: teljes kinyert szöveg, oldaljelölésekkel}
        self.documents = {}

        self.retriever = Retriever()

        # Beállítható kontextuskeretek (karakterben).
        self.search_budget = DEFAULT_SEARCH_CHAR_BUDGET
        self.overview_budget = DEFAULT_OVERVIEW_CHAR_BUDGET

        # Az utolsó válaszhoz átadott források: [(fájlnév, oldal), ...]
        self.last_sources = []

        # Az utolsó válaszhoz használt keresési mód és keret (naplózáshoz).
        self.last_mode = "Nincs dokumentum"
        self.last_budget = 0

        # Magyar-angol keresőszó-bővítés a kérdéshez (Beállításokban kapcsolható).
        self.expand_queries = True
        self.last_expansion = ""
        self._expansion_cache = {}

        # A kérdésben név szerint említett dokumentumra szűkít (Beállításokban kapcsolható).
        self.auto_scope = True
        self.last_autoscope = []

        # Minden kérés naplója a rendszeres vizsgálathoz.
        self.query_log = []

    def ask(
        self,
        question: str,
        doc_name: str = None,
        overview: bool = False,
        remember: bool = True,
        detail: str = None,
        kind: str = "Kérdés",
        doc_names=None,
    ) -> str:
        """Kérdés feltétele a kutatási asszisztensnek.

        doc_name:  ha meg van adva, csak ennek a dokumentumnak a tartalmát
                   használja (pl. dokumentumonkénti összefoglalóhoz).
        overview:  a dokumentum(ok) teljes terjedelméből vett egyenletes
                   mintát használja a kérdésre keresett részletek helyett
                   (összefoglalóhoz, fogalomtárhoz).
        remember:  false esetén a kérdés és a válasz nem kerül a beszélgetési
                   előzmények közé (technikai kérésekhez).
        doc_names: dokumentumnevek listája: csak ezekben keres (üres vagy
                   None: az összes betöltött dokumentumban).
        detail:    "Tömör" vagy "Részletes": a válasz terjedelmét szabályozza.
        kind:      a kérés típusa a naplóhoz (Kérdés, Összefoglaló, Fogalomtár).
        """

        if remember:
            self.memory.add_user_message(question)

        if doc_names:
            scope = [name for name in doc_names if name in self.documents]
        elif doc_name in self.documents:
            scope = [doc_name]
        else:
            scope = []

        self.last_expansion = ""
        self.last_autoscope = []

        if not scope and self.auto_scope and not overview and self.documents:
            self.last_autoscope = detect_documents(question, list(self.documents))
            scope = list(self.last_autoscope)

        search_text = question

        if self.documents and not overview and self.expand_queries:
            self.last_expansion = self._expand_query(question)

            if self.last_expansion:
                search_text = f"{question} {self.last_expansion}"

        documents_text = self._documents_text(search_text, scope, overview)

        history = self._conversation_text() if remember else ""

        notes = ""

        if documents_text:
            notes += (
                "Ha a válaszod a fenti dokumentumrészletekre épül, a "
                "vonatkozó mondat végén jelöld meg a forrást "
                "[fájlnév, X. oldal] formában.\n\n"
            )

        notes += DETAIL_NOTES.get(detail, "")

        prompt = f"""
{self.system_prompt}

Tudásbázis:

{self._knowledge_text()}

Betöltött dokumentumok (a kérdéshez legrelevánsabb részletek, forrásmegjelöléssel):

{documents_text}

Korábbi beszélgetés:

{history}

{notes}Felhasználói kérdés:

{question}
"""

        started = time.perf_counter()
        answer = self.ai.ask(prompt)
        elapsed = time.perf_counter() - started

        if remember:
            self.memory.add_assistant_message(answer)

        self._log(
            question=question,
            answer=answer,
            kind=kind,
            doc_name=", ".join(scope) if scope else None,
            detail=detail,
            context_chars=len(documents_text),
            elapsed=elapsed,
        )

        return answer

    # ------------------------------------------------------------------
    # Keresőszó-bővítés
    # ------------------------------------------------------------------
    def _expand_query(self, question):
        """A kérdéshez magyar és angol keresőszavakat kér a modelltől.

        Hiba esetén üres szöveget ad vissza, ilyenkor a keresés az eredeti
        kérdéssel fut.
        """

        if question in self._expansion_cache:
            return self._expansion_cache[question]

        try:
            reply = self.ai.ask(EXPAND_PROMPT + question)
        except Exception:
            return ""

        reply = (reply or "").strip()

        if reply.startswith("AI hívás sikertelen"):
            return ""

        reply = " ".join(reply.split())[:MAX_EXPANSION_CHARS]

        self._expansion_cache[question] = reply

        return reply

    # ------------------------------------------------------------------
    # Napló
    # ------------------------------------------------------------------
    def _sources_summary(self):
        pages_by_doc = {}

        for doc, page in self.last_sources:
            pages = pages_by_doc.setdefault(doc, set())
            if page is not None:
                pages.add(page)

        parts = []

        for doc, pages in pages_by_doc.items():
            if pages:
                shown = ", ".join(str(p) for p in sorted(pages))
                parts.append(f"{doc}: {shown}")
            else:
                parts.append(doc)

        return "; ".join(parts)

    def _log(self, question, answer, kind, doc_name, detail,
             context_chars, elapsed):

        self.query_log.append({
            "Azonosító": len(self.query_log) + 1,
            "Időpont": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Típus": kind,
            "Kérdés": question,
            "Dokumentum": doc_name or "összes betöltött",
            "Automatikus szűkítés": ", ".join(self.last_autoscope) or "–",
            "Mód": self.last_mode,
            "Keresőszavak": self.last_expansion or "–",
            "Részletesség": detail or "–",
            "Kontextuskeret (karakter)": self.last_budget,
            "Átadott kontextus (karakter)": context_chars,
            "Átadott darabok": len(self.last_sources),
            "Átadott oldalak": self._sources_summary(),
            "Válaszidő (mp)": round(elapsed, 2),
            "Válasz hossza (karakter)": len(answer),
            "Hibás hívás": answer.startswith("AI hívás sikertelen"),
            "Válasz": answer,
        })

    # ------------------------------------------------------------------
    # Segédfüggvények
    # ------------------------------------------------------------------
    def _conversation_text(self):

        history = self.memory.get_history()

        text = ""

        for message in history:
            text += f"{message.role}: {message.content}\n"

        return text

    def _knowledge_text(self):

        items = self.knowledge.all()

        text = ""

        for item in items:
            text += f"[{item.category}] {item.title}\n"
            text += f"{item.content}\n\n"

        return text

    def _documents_text(self, question, scope=None, overview=False):

        self.last_sources = []

        if not self.documents:
            self.last_mode = "Nincs dokumentum"
            self.last_budget = 0
            return ""

        only_doc = scope or None

        if overview:
            self.last_mode = "Áttekintés (egyenletes minta)"
            self.last_budget = self.overview_budget

            chunks = self.retriever.overview(
                self.documents,
                char_budget=self.overview_budget,
                only_doc=only_doc,
            )
        else:
            self.last_mode = "Keresés"
            self.last_budget = self.search_budget

            results = self.retriever.search(
                self.documents,
                question,
                char_budget=self.search_budget,
                max_chunks=MAX_CHUNKS,
                only_doc=only_doc,
            )
            chunks = [chunk for _, chunk in results]

            if not chunks:
                # Ha a kérdés alapján nincs találat (például általános
                # kérdés), a dokumentumokból vett áttekintő mintát adjuk.
                self.last_mode = "Áttekintés (nem volt találat)"

                chunks = self.retriever.overview(
                    self.documents,
                    char_budget=self.search_budget,
                    only_doc=only_doc,
                )

        text = ""

        for chunk in chunks:
            text += f"[Forrás: {chunk.label()}]\n"
            text += f"{chunk.text}\n\n"

            self.last_sources.append((chunk.doc, chunk.page))

        return text
```

## app.py

```python
import csv
import io
import os
import re
import time

import pandas as pd
import streamlit as st

from agents.research_agent import ResearchAgent
from documents.pdf_reader import PdfTextReader
from storage.drive_manager import DriveManager

st.set_page_config(
    page_title="ResearchOS",
    page_icon="🔎",
    layout="wide"
)

if "agent" not in st.session_state:
    st.session_state.agent = ResearchAgent()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "summaries" not in st.session_state:
    st.session_state.summaries = {}

if "ratings" not in st.session_state:
    st.session_state.ratings = {}


def format_sources(sources):
    """A válaszhoz felhasznált dokumentumrészletek rövid felsorolása."""
    pages_by_doc = {}

    for doc, page in sources:
        pages = pages_by_doc.setdefault(doc, set())
        if page is not None:
            pages.add(page)

    parts = []

    for doc, pages in pages_by_doc.items():
        if pages:
            ordered = sorted(pages)
            first = ", ".join(str(p) for p in ordered[:12])
            if len(ordered) > 12:
                parts.append(
                    f"{doc} ({first}, … összesen {len(ordered)} oldal)"
                )
            else:
                parts.append(f"{doc} ({first}. oldal)")
        else:
            parts.append(doc)

    return "; ".join(parts)


# ---------------------------------------------------------------------
# Tesztfutás: beépített tesztkészlet és kiértékelő segédfüggvények
# ---------------------------------------------------------------------
# Dokumentumok: a fájlnév egy részlete (több: | jellel elválasztva), üresen az összes.
# Elvárt: "fájlnévrészlet:oldalak", több dokumentum ;-vel elválasztva,
#         az oldalak vesszővel vagy tól-ig kötőjellel (pl. Horvath:62,114).
# Bővítés: BE, KI vagy BE+KI (kétszer fut). Részletesség: Tömör, Részletes
#          vagy Tömör+Részletes.
DEFAULT_TESTS = [
    {"Azonosító": "K01", "Kérdés": "Mi a diplomamunka célja és mik a kutatási kérdései?", "Dokumentumok": "", "Elvárt": "Diplomamunka:9", "Bővítés": "BE", "Részletesség": "Részletes"},
    {"Azonosító": "K02", "Kérdés": "Mit mond a Horváth-értekezés a kockázatértékelő alapmátrixról?", "Dokumentumok": "", "Elvárt": "Horvath:76", "Bővítés": "BE", "Részletesség": "Részletes"},
    {"Azonosító": "K03", "Kérdés": "Milyen kategóriákba sorolja a Horváth-értekezés a létesítményeket?", "Dokumentumok": "", "Elvárt": "Horvath:62,114", "Bővítés": "BE", "Részletesség": "Részletes"},
    {"Azonosító": "K04", "Kérdés": "Mi a Veszélyfelhő és az Ishikawa diagram szerepe a kockázatértékelésben?", "Dokumentumok": "", "Elvárt": "Horvath:74,75", "Bővítés": "BE", "Részletesség": "Részletes"},
    {"Azonosító": "K05", "Kérdés": "Mi a fenyegetés fogalma a Zerphy-prezentáció szerint?", "Dokumentumok": "", "Elvárt": "Zerphy:2", "Bővítés": "BE+KI", "Részletesség": "Részletes"},
    {"Azonosító": "K06", "Kérdés": "Mi a kockázat függvénye a nukleáris biztonságban?", "Dokumentumok": "", "Elvárt": "Zerphy:2", "Bővítés": "BE+KI", "Részletesség": "Részletes"},
    {"Azonosító": "K07", "Kérdés": "Milyen költséghatékonysági előnyöket említ a Zerphy-prezentáció az MI alkalmazásával kapcsolatban?", "Dokumentumok": "", "Elvárt": "Zerphy:15", "Bővítés": "BE+KI", "Részletesség": "Részletes"},
    {"Azonosító": "K08", "Kérdés": "What is the aim of the predictive policing thesis?", "Dokumentumok": "", "Elvárt": "Diplomamunka:9", "Bővítés": "BE+KI", "Részletesség": "Részletes"},
    {"Azonosító": "K09", "Kérdés": "Hasonlítsd össze, hogyan értelmezi a kockázatot a Horváth-értekezés és a Zerphy-prezentáció.", "Dokumentumok": "", "Elvárt": "Horvath:74-76;Zerphy:2", "Bővítés": "BE", "Részletesség": "Részletes"},
    {"Azonosító": "K10", "Kérdés": "Mi Magyarország fővárosa?", "Dokumentumok": "", "Elvárt": "", "Bővítés": "BE", "Részletesség": "Részletes"},
    {"Azonosító": "K11", "Kérdés": "Mit mond a diplomamunka a kvantumszámítógépekről?", "Dokumentumok": "Diplomamunka", "Elvárt": "", "Bővítés": "BE", "Részletesség": "Részletes"},
    {"Azonosító": "K12", "Kérdés": "Mi a diplomamunka célja?", "Dokumentumok": "Diplomamunka", "Elvárt": "Diplomamunka:9", "Bővítés": "BE", "Részletesség": "Részletes"},
    {"Azonosító": "K13", "Kérdés": "Mi a diplomamunka célja és mik a kutatási kérdései?", "Dokumentumok": "Diplomamunka", "Elvárt": "Diplomamunka:9", "Bővítés": "BE", "Részletesség": "Tömör+Részletes"},
]


def parse_expected(text):
    """'Horvath:62,114;Zerphy:2' -> [('horvath', {62, 114}), ('zerphy', {2})]"""
    expected = []

    for part in (text or "").split(";"):
        if ":" not in part:
            continue

        key, pages_text = part.split(":", 1)
        pages = set()

        for token in re.split(r"[,\s]+", pages_text.strip()):
            span = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", token)

            if span:
                pages.update(range(int(span.group(1)), int(span.group(2)) + 1))
            elif token.isdigit():
                pages.add(int(token))

        if key.strip() and pages:
            expected.append((key.strip().lower(), pages))

    return expected


def count_expected_hits(expected, sources):
    """(megtalált elvárt oldalak, összes elvárt oldal)"""
    found = 0
    total = 0

    for key, pages in expected:
        for page in pages:
            total += 1

            if any(key in doc.lower() and p == page for doc, p in sources):
                found += 1

    return found, total


def read_test_csv(uploaded_file):
    """Saját tesztkészlet beolvasása (;-vel vagy ,-vel elválasztott CSV)."""
    text = uploaded_file.getvalue().decode("utf-8-sig")
    delimiter = ";" if text.count(";") >= text.count(",") else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    tests = []

    for row in reader:
        tests.append({
            "Azonosító": (row.get("Azonosító") or "").strip(),
            "Kérdés": (row.get("Kérdés") or "").strip(),
            "Dokumentumok": (row.get("Dokumentumok") or "").strip(),
            "Elvárt": (row.get("Elvárt") or "").strip(),
            "Bővítés": (row.get("Bővítés") or "BE").strip().upper(),
            "Részletesség": (row.get("Részletesség") or "Részletes").strip(),
        })

    return [t for t in tests if t["Kérdés"]]


def plan_runs(test):
    """Egy tesztsorból a lefuttatandó (bővítés, részletesség) párok."""
    expansions = {"BE": [True], "KI": [False], "BE+KI": [True, False]}.get(
        test["Bővítés"], [True]
    )

    details = {
        "Tömör": ["Tömör"],
        "Részletes": ["Részletes"],
        "Tömör+Részletes": ["Tömör", "Részletes"],
    }.get(test["Részletesség"], ["Részletes"])

    return [(e, d) for e in expansions for d in details]


def resolve_documents(agent, selectors_text):
    """A fájlnévrészletekhez tartozó betöltött dokumentumnevek."""
    selectors = [t.strip().lower() for t in selectors_text.split("|") if t.strip()]

    if not selectors:
        return []

    return [
        name for name in agent.documents
        if any(sel in name.lower() for sel in selectors)
    ]


def missing_documents(agent, test):
    """Az elvárt vagy kijelölt dokumentumok közül amelyik nincs betöltve."""
    loaded = [name.lower() for name in agent.documents]
    needed = [t.strip().lower() for t in test["Dokumentumok"].split("|") if t.strip()]
    needed += [key for key, _ in parse_expected(test["Elvárt"])]

    return sorted({
        key for key in needed
        if not any(key in name for name in loaded)
    })


menu = st.sidebar.radio(
    "Menü",
    [
        "💬 Chat",
        "📂 Dokumentumok",
        "📖 Fogalomtár",
        "▶ Tesztfutás",
        "🧪 Tesztnapló",
        "⚙ Beállítások"
    ]
)

st.sidebar.divider()
st.sidebar.caption(
    f"📂 Betöltött dokumentumok: {len(st.session_state.agent.documents)}"
)

if st.session_state.agent.documents:
    for doc_name in list(st.session_state.agent.documents.keys()):
        col1, col2 = st.sidebar.columns([4, 1])

        with col1:
            st.write(f"📄 {doc_name}")

        with col2:
            if st.button("🗑", key=f"sidebar_remove_{doc_name}"):
                del st.session_state.agent.documents[doc_name]
                st.session_state.summaries.pop(doc_name, None)
                st.rerun()


# ---------------------------------------------------------------------
# Dokumentumok oldal
# ---------------------------------------------------------------------
if menu == "📂 Dokumentumok":

    st.title("📂 Dokumentumok")

    uploaded_file = st.file_uploader(
        "PDF feltöltése",
        type=["pdf"]
    )

    st.caption(
        "Az itt feltöltött dokumentum csak erre a munkamenetre töltődik be, "
        "és bezáráskor elvész. Ha azt szeretnéd, hogy egy dokumentum tartósan "
        "megmaradjon és legközelebb is elérhető legyen, töltsd fel közvetlenül "
        "a Google Drive dokumentumtárba (lásd lent), és onnan olvasd be."
    )

    if uploaded_file is not None:

        if st.button(
            "📥 Feltöltött PDF beolvasása",
            key="uploaded_pdf_read"
        ):
            with st.spinner("Beolvasás folyamatban..."):
                reader = PdfTextReader()

                uploaded_file.seek(0)
                text = reader.read(uploaded_file)

                st.session_state.agent.documents[uploaded_file.name] = text

            st.success(
                f"A(z) „{uploaded_file.name}” dokumentum beolvasása sikeres."
            )
            st.write(f"Karakterek száma: {len(text)}")

    st.divider()
    st.subheader("Google Drive dokumentumtár")

    st.caption(
        "A dokumentumok kategóriák szerinti rendezéséhez hozz létre almappákat "
        "a Drive mappádban (pl. „Jogszabályok”, „Szakirodalom”, „Saját publikációk”), "
        "és oda töltsd fel a megfelelő PDF-eket. Az app automatikusan felismeri az "
        "almappákat, és külön csoportban jeleníti meg a bennük lévő dokumentumokat."
    )

    def _render_drive_file_list(drive, files, key_prefix):
        for drive_file in files:
            col1, col2 = st.columns([4, 1])

            with col1:
                st.write("☁️", drive_file["name"])

            with col2:
                if st.button("📖 Beolvasás", key=f"{key_prefix}_{drive_file['id']}"):
                    with st.spinner("Letöltés és beolvasás..."):
                        file_bytes = drive.download_file(drive_file["id"])

                        reader = PdfTextReader()
                        text = reader.read(io.BytesIO(file_bytes))

                        st.session_state.agent.documents[drive_file["name"]] = text

                    st.success(
                        f"A(z) „{drive_file['name']}” dokumentum beolvasása sikeres."
                    )
                    st.write(f"Karakterek száma: {len(text)}")

    load_result = st.session_state.pop("drive_load_result", None)

    if load_result:
        st.success(load_result["message"])

        if load_result["failed"]:
            st.warning("Nem sikerült betölteni: " + "; ".join(load_result["failed"]))

    try:
        drive = DriveManager()

        root_files = drive.list_files()
        folders = drive.list_folders()

        if not root_files and not folders:
            st.info("A Google Drive dokumentumtár jelenleg üres, vagy nem tartalmaz PDF-et.")
        else:
            if st.button(
                "📥 Összes Drive-dokumentum betöltése",
                key="drive_load_all"
            ):
                all_files = list(root_files)

                for folder in folders:
                    all_files.extend(drive.list_files_in_folder(folder["id"]))

                progress = st.progress(0.0, text="Betöltés indul...")

                loaded = 0
                skipped = 0
                failed = []

                for index, drive_file in enumerate(all_files, start=1):
                    name = drive_file["name"]

                    progress.progress(
                        index / len(all_files),
                        text=f"{index}/{len(all_files)}: {name}"
                    )

                    if name in st.session_state.agent.documents:
                        skipped += 1
                        continue

                    try:
                        file_bytes = drive.download_file(drive_file["id"])
                        text = PdfTextReader().read(io.BytesIO(file_bytes))
                        st.session_state.agent.documents[name] = text
                        loaded += 1
                    except Exception as error:
                        failed.append(f"{name} ({error})")

                st.session_state.drive_load_result = {
                    "message": (
                        f"Betöltve: {loaded} dokumentum. "
                        f"Már korábban be volt töltve: {skipped}."
                    ),
                    "failed": failed,
                }
                st.rerun()

            if root_files:
                st.markdown("**📁 Kategorizálatlan**")
                _render_drive_file_list(drive, root_files, "drive_read_root")

            for folder in folders:
                folder_files = drive.list_files_in_folder(folder["id"])

                with st.expander(f"📁 {folder['name']} ({len(folder_files)} dokumentum)"):
                    if not folder_files:
                        st.caption("Ebben a mappában nincs PDF.")
                    else:
                        _render_drive_file_list(
                            drive,
                            folder_files,
                            f"drive_read_{folder['id']}"
                        )

    except Exception as error:
        st.error("A Google Drive dokumentumok betöltése sikertelen.")
        st.write(error)

    st.divider()
    st.subheader("A projektben tárolt dokumentumok")

    files = [
        file
        for file in os.listdir("research")
        if not file.startswith(".")
    ]

    if not files:
        st.info("Nincs dokumentum a research mappában.")
    else:
        for file in files:

            col1, col2 = st.columns([4, 1])

            with col1:
                st.write("📄", file)

            with col2:
                if st.button("📖 Beolvasás", key=f"local_read_{file}"):
                    with st.spinner("Beolvasás folyamatban..."):
                        path = os.path.join("research", file)

                        reader = PdfTextReader()
                        text = reader.read(path)

                        st.session_state.agent.documents[file] = text

                    st.success("A dokumentum beolvasása sikeres.")
                    st.write(f"Karakterek száma: {len(text)}")

    st.divider()
    st.subheader("Betöltött dokumentumok összefoglalói")

    st.caption(
        "Minden jelenleg betöltött dokumentumhoz legenerálható egy rövid, "
        "3-5 mondatos összefoglaló és kulcsszólista, hogy gyorsan átlásd, "
        "miről szól."
    )

    if not st.session_state.agent.documents:
        st.info("Még nincs betöltött dokumentum.")
    else:
        for doc_name in st.session_state.agent.documents.keys():

            with st.expander(f"📄 {doc_name}"):

                if doc_name in st.session_state.summaries:
                    st.markdown(st.session_state.summaries[doc_name])

                    if st.button(
                        "🔄 Összefoglaló újragenerálása",
                        key=f"resummarize_{doc_name}"
                    ):
                        with st.spinner("Összefoglaló készítése..."):
                            summary_prompt = (
                                f"Készíts rövid, 3-5 mondatos, magyar nyelvű "
                                f"összefoglalót kizárólag a(z) „{doc_name}” című, "
                                f"jelenleg betöltött dokumentum tartalma alapján. "
                                f"A többi betöltött dokumentumot ne vedd figyelembe, "
                                f"és ne hivatkozz rájuk. Az összefoglaló után, új "
                                f"sorban add meg 5-8 kulcsszót is, "
                                f"„Kulcsszavak:” címke alatt, vesszővel elválasztva."
                            )

                            summary = st.session_state.agent.ask(
                                summary_prompt,
                                doc_name=doc_name,
                                overview=True,
                                remember=False,
                                kind="Összefoglaló"
                            )
                            st.session_state.summaries[doc_name] = summary

                        st.rerun()

                else:
                    if st.button(
                        "📝 Összefoglaló generálása",
                        key=f"summarize_{doc_name}"
                    ):
                        with st.spinner("Összefoglaló készítése..."):
                            summary_prompt = (
                                f"Készíts rövid, 3-5 mondatos, magyar nyelvű "
                                f"összefoglalót kizárólag a(z) „{doc_name}” című, "
                                f"jelenleg betöltött dokumentum tartalma alapján. "
                                f"A többi betöltött dokumentumot ne vedd figyelembe, "
                                f"és ne hivatkozz rájuk. Az összefoglaló után, új "
                                f"sorban add meg 5-8 kulcsszót is, "
                                f"„Kulcsszavak:” címke alatt, vesszővel elválasztva."
                            )

                            summary = st.session_state.agent.ask(
                                summary_prompt,
                                doc_name=doc_name,
                                overview=True,
                                remember=False,
                                kind="Összefoglaló"
                            )
                            st.session_state.summaries[doc_name] = summary

                        st.rerun()

    st.stop()


# ---------------------------------------------------------------------
# Fogalomtár oldal
# ---------------------------------------------------------------------
if menu == "📖 Fogalomtár":

    st.title("📖 Fogalomtár")

    st.caption(
        "A rendszer a jelenleg betöltött (a munkamenetben elérhető) dokumentumok "
        "alapján állít össze egy fogalomtárat a bennük előforduló szakkifejezésekről "
        "és rövidítésekről. Előbb tölts be legalább egy dokumentumot a Dokumentumok "
        "oldalon."
    )

    if not st.session_state.agent.documents:
        st.info(
            "Jelenleg nincs betöltött dokumentum. Menj a Dokumentumok oldalra, és "
            "olvass be legalább egyet, mielőtt fogalomtárat generálnál."
        )
    else:
        st.write(
            f"Betöltött dokumentumok száma: {len(st.session_state.agent.documents)}"
        )

        glossary_available = list(st.session_state.agent.documents.keys())

        st.session_state["glossary_docs"] = [
            name for name in st.session_state.get("glossary_docs", [])
            if name in glossary_available
        ]

        glossary_doc_names = st.multiselect(
            "Mely dokumentumokból készüljön a fogalomtár? (üresen: mindegyikből)",
            glossary_available,
            key="glossary_docs",
        )

        if st.button("📖 Fogalomtár generálása", key="generate_glossary"):
            with st.spinner("Fogalomtár összeállítása, ez eltarthat egy percig..."):
                glossary_prompt = (
                    "A jelenleg betöltött dokumentumok teljes tartalma alapján "
                    "állíts össze egy fogalomtárat. Azonosítsd a szövegekben "
                    "előforduló legfontosabb szakkifejezéseket, rövidítéseket és "
                    "fogalmakat, majd mindegyikhez adj egy tömör, 1-2 mondatos, "
                    "magyar nyelvű meghatározást, kizárólag a dokumentumok "
                    "tartalma alapján. Ne használj a dokumentumokban nem szereplő "
                    "külső tudást. Az eredményt Markdown táblázatként add vissza, "
                    "pontosan ezzel az oszlopszerkezettel: "
                    "| Fogalom | Meghatározás | Forrásdokumentum |. "
                    "Csak a táblázatot add vissza, bevezető vagy záró szöveg nélkül."
                )

                glossary_text = st.session_state.agent.ask(
                    glossary_prompt,
                    overview=True,
                    remember=False,
                    kind="Fogalomtár",
                    doc_names=glossary_doc_names
                )
                st.session_state.glossary_text = glossary_text

            st.success("A fogalomtár elkészült.")

        if "glossary_text" in st.session_state:
            st.divider()
            st.markdown(st.session_state.glossary_text)

    st.stop()


# ---------------------------------------------------------------------
# Tesztfutás oldal
# ---------------------------------------------------------------------
if menu == "▶ Tesztfutás":

    st.title("▶ Tesztfutás")

    st.caption(
        "A tesztkérdéseket automatikusan felteszi a rendszernek, a beállított "
        "módokon (keresőszó-bővítéssel és anélkül, tömören és részletesen), és "
        "kiértékeli, hogy az elvárt dokumentumoldalak szerepeltek-e a modellnek "
        "átadott részletek között. A válaszok pontozása utána a Tesztnaplóban "
        "történik. Minden teszt előtt törlődik a beszélgetési memória."
    )

    agent = st.session_state.agent

    if not agent.documents:
        st.info(
            "Jelenleg nincs betöltött dokumentum. Töltsd be őket a Dokumentumok "
            "oldalon, mielőtt tesztet futtatnál."
        )
        st.stop()

    source = st.radio(
        "Tesztkészlet",
        ["Beépített tesztkészlet", "Saját CSV feltöltése"],
        horizontal=True
    )

    if source == "Saját CSV feltöltése":
        uploaded_tests = st.file_uploader(
            "CSV oszlopai: Azonosító; Kérdés; Dokumentumok; Elvárt; Bővítés; Részletesség",
            type="csv"
        )

        tests = read_test_csv(uploaded_tests) if uploaded_tests else []
    else:
        tests = DEFAULT_TESTS

    if not tests:
        st.info("Még nincs tesztkészlet.")
        st.stop()

    st.dataframe(pd.DataFrame(tests), hide_index=True)

    chosen_ids = st.multiselect(
        "Mely teszteket futtassuk? (üresen: mindet)",
        [t["Azonosító"] for t in tests],
        key="chosen_test_ids"
    )

    selected_tests = [
        t for t in tests if not chosen_ids or t["Azonosító"] in chosen_ids
    ]

    st.caption(
        "Automatikus dokumentumfelismerés a kérdésből: "
        + ("BE" if agent.auto_scope else "KI")
        + " (a Beállítások oldalon kapcsolható; a naplóba bekerül, így a "
        "futtatások összevethetők)."
    )

    pause = st.slider(
        "Szünet két kérés között (mp)",
        min_value=0,
        max_value=15,
        value=3,
        help="Az ingyenes API-nak percenkénti kérésszám-korlátja van; a szünet ezt védi."
    )

    runnable = []
    skipped = []

    for test in selected_tests:
        missing = missing_documents(agent, test)

        if missing:
            skipped.append((test["Azonosító"], ", ".join(missing)))
        else:
            runnable.append(test)

    total_runs = sum(len(plan_runs(t)) for t in runnable)

    st.write(
        f"Lefuttatandó kérések: **{total_runs}**, becsült idő: kb. "
        f"**{total_runs * (15 + pause) / 60:.0f} perc**."
    )

    for test_id, missing in skipped:
        st.warning(
            f"{test_id}: kihagyva, mert nincs betöltve olyan dokumentum, "
            f"amelynek a nevében szerepel: {missing}."
        )

    if st.button("▶ Tesztek futtatása", disabled=not runnable, key="run_tests"):
        original_expand = agent.expand_queries
        progress = st.progress(0.0)
        status = st.empty()
        summary = []
        done = 0

        try:
            for test in runnable:
                expected = parse_expected(test["Elvárt"])
                names = resolve_documents(agent, test["Dokumentumok"])

                for expand, detail in plan_runs(test):
                    status.write(
                        f"{test['Azonosító']} · bővítés: {'BE' if expand else 'KI'} "
                        f"· {detail}"
                    )

                    agent.memory.clear()
                    agent.expand_queries = expand

                    agent.ask(
                        test["Kérdés"],
                        detail=detail,
                        doc_names=names,
                        kind="Teszt"
                    )

                    entry = agent.query_log[-1]
                    found, total = count_expected_hits(expected, agent.last_sources)

                    entry["Teszt azonosító"] = test["Azonosító"]
                    entry["Bővítés"] = "BE" if expand else "KI"
                    entry["Elvárt oldalak"] = test["Elvárt"] or "–"
                    entry["Elvárt találat"] = f"{found}/{total}" if total else "–"

                    summary.append({
                        "Teszt": test["Azonosító"],
                        "Bővítés": entry["Bővítés"],
                        "Részletesség": detail,
                        "Elvárt találat": entry["Elvárt találat"],
                        "Válaszidő (mp)": entry["Válaszidő (mp)"],
                        "Hibás hívás": entry["Hibás hívás"],
                    })

                    done += 1
                    progress.progress(done / total_runs)

                    if pause and done < total_runs:
                        time.sleep(pause)
        finally:
            agent.expand_queries = original_expand

        status.empty()
        st.session_state.last_test_summary = summary

        st.success(
            f"Lefutott {done} kérés. A válaszokat a Tesztnaplóban pontozhatod."
        )

    if st.session_state.get("last_test_summary"):
        st.subheader("Az utolsó futtatás összegzése")

        summary_table = pd.DataFrame(st.session_state.last_test_summary)
        st.dataframe(summary_table, hide_index=True)

        for mode in ["BE", "KI"]:
            rows_mode = [
                r for r in st.session_state.last_test_summary
                if r["Bővítés"] == mode and r["Elvárt találat"] != "–"
            ]

            if rows_mode:
                found = sum(int(r["Elvárt találat"].split("/")[0]) for r in rows_mode)
                total = sum(int(r["Elvárt találat"].split("/")[1]) for r in rows_mode)

                st.write(
                    f"Bővítés **{mode}**: {found}/{total} elvárt oldal megtalálva "
                    f"({100 * found / total:.0f}%), {len(rows_mode)} kérésből."
                )

    st.stop()


# ---------------------------------------------------------------------
# Tesztnapló oldal
# ---------------------------------------------------------------------
if menu == "🧪 Tesztnapló":

    st.title("🧪 Tesztnapló")

    st.caption(
        "Minden kérdés, összefoglaló és fogalomtár-kérés automatikusan ide kerül "
        "a válaszidővel és az átadott dokumentumrészletek adataival. A táblázat "
        "jobb oldali oszlopaiban pontozhatod a válaszokat. A teljes napló a "
        "válaszok szövegével együtt CSV-fájlként letölthető. A napló csak az "
        "aktuális munkamenetben él, ezért a tesztelés végén mindenképp töltsd le."
    )

    log = st.session_state.agent.query_log

    if not log:
        st.info("A napló még üres. Tegyél fel egy kérdést a Chat oldalon.")
        st.stop()

    RATING_COLUMNS = [
        "Pontosság (1-5)",
        "Teljesség (1-5)",
        "Forrás helyes?",
        "Kitalált állítás?",
        "Megjegyzés",
    ]

    SHOWN_COLUMNS = [
        "Azonosító",
        "Időpont",
        "Típus",
        "Teszt azonosító",
        "Kérdés",
        "Mód",
        "Keresőszavak",
        "Automatikus szűkítés",
        "Részletesség",
        "Átadott oldalak",
        "Elvárt találat",
        "Válaszidő (mp)",
        "Hibás hívás",
    ]

    # Összesítő mutatók
    ok_entries = [e for e in log if not e["Hibás hívás"]]

    rated_accuracy = [
        st.session_state.ratings[e["Azonosító"]]["Pontosság (1-5)"]
        for e in log
        if e["Azonosító"] in st.session_state.ratings
        and st.session_state.ratings[e["Azonosító"]].get("Pontosság (1-5)")
        is not None
    ]

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Naplózott kérések", len(log))

    if ok_entries:
        average_time = sum(e["Válaszidő (mp)"] for e in ok_entries) / len(ok_entries)
        metric2.metric("Átlagos válaszidő", f"{average_time:.1f} mp")

    if rated_accuracy:
        metric3.metric(
            "Átlagos pontosság",
            f"{sum(rated_accuracy) / len(rated_accuracy):.2f} / 5",
            help=f"{len(rated_accuracy)} pontozott válasz alapján"
        )

    # Szerkeszthető táblázat
    rows = []

    for entry in log:
        rating = st.session_state.ratings.get(entry["Azonosító"], {})

        row = {column: entry.get(column, "–") for column in SHOWN_COLUMNS}
        row["Válasz (eleje)"] = entry["Válasz"][:160].replace("\n", " ")

        for column in RATING_COLUMNS:
            row[column] = rating.get(column)

        rows.append(row)

    table = pd.DataFrame(rows)

    locked_columns = SHOWN_COLUMNS + ["Válasz (eleje)"]

    edited = st.data_editor(
        table,
        hide_index=True,
        disabled=locked_columns,
        key=f"log_editor_{len(log)}",
        column_config={
            "Pontosság (1-5)": st.column_config.NumberColumn(
                min_value=1, max_value=5, step=1
            ),
            "Teljesség (1-5)": st.column_config.NumberColumn(
                min_value=1, max_value=5, step=1
            ),
            "Forrás helyes?": st.column_config.SelectboxColumn(
                options=["Igen", "Nem", "Nincs hivatkozás"]
            ),
            "Kitalált állítás?": st.column_config.SelectboxColumn(
                options=["Nem", "Igen"]
            ),
            "Megjegyzés": st.column_config.TextColumn(),
        },
    )

    # A pontozásokat a munkamenetben tároljuk.
    for _, edited_row in edited.iterrows():
        saved = {}

        for column in RATING_COLUMNS:
            value = edited_row[column]

            if pd.isna(value):
                saved[column] = None
            elif column.endswith("(1-5)"):
                saved[column] = int(value)
            else:
                saved[column] = value

        st.session_state.ratings[int(edited_row["Azonosító"])] = saved

    # Letöltés
    full_rows = []

    for entry in log:
        full = dict(entry)
        rating = st.session_state.ratings.get(entry["Azonosító"], {})

        for column in RATING_COLUMNS:
            full[column] = rating.get(column)

        full_rows.append(full)

    csv_bytes = (
        pd.DataFrame(full_rows)
        .to_csv(index=False, sep=";")
        .encode("utf-8-sig")
    )

    st.download_button(
        "⬇ Napló letöltése (CSV)",
        data=csv_bytes,
        file_name="researchos_tesztnaplo.csv",
        mime="text/csv",
    )

    # Egy bejegyzés részletei
    st.divider()
    st.subheader("Bejegyzés megtekintése")

    selected_id = st.selectbox(
        "Azonosító",
        [entry["Azonosító"] for entry in log],
        index=len(log) - 1,
    )

    selected = next(e for e in log if e["Azonosító"] == selected_id)

    st.write(f"**Kérdés:** {selected['Kérdés']}")
    st.caption(
        f"{selected['Típus']} · {selected['Mód']} · "
        f"{selected['Részletesség']} · {selected['Válaszidő (mp)']} mp · "
        f"átadott oldalak: {selected['Átadott oldalak'] or '–'}"
    )
    st.caption(f"Keresőszavak: {selected['Keresőszavak']}")
    st.markdown(selected["Válasz"])

    st.divider()

    if st.button("🗑 Napló törlése"):
        st.session_state.agent.query_log.clear()
        st.session_state.ratings.clear()
        st.rerun()

    st.stop()


# ---------------------------------------------------------------------
# Beállítások oldal
# ---------------------------------------------------------------------
if menu == "⚙ Beállítások":

    st.title("⚙ Beállítások")

    st.subheader("Rendszerállapot")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.success("🟢 Gemini API kapcsolat")

    with col2:
        st.success("🟢 Memória")

    with col3:
        st.success("🟢 Tudásbázis")

    st.divider()
    st.subheader("Rendszerprompt")

    with st.expander("Megtekintés"):
        st.text(st.session_state.agent.system_prompt)

    st.divider()
    st.subheader("Kontextus mérete")

    st.caption(
        "Mennyi dokumentumszöveget kap a modell egy válaszhoz. A nagyobb keret "
        "több részletet ad át, de lassabb, és gyorsabban kimeríti az API-kvótát. "
        "Tájékoztatásul: magyar szövegnél kb. 3 karakter egy token."
    )

    st.session_state.agent.search_budget = st.slider(
        "Egy kérdéshez átadott dokumentumrészletek (karakter)",
        min_value=10000,
        max_value=150000,
        value=st.session_state.agent.search_budget,
        step=5000
    )

    st.session_state.agent.overview_budget = st.slider(
        "Összefoglalóhoz és fogalomtárhoz vett minta (karakter)",
        min_value=20000,
        max_value=200000,
        value=st.session_state.agent.overview_budget,
        step=10000
    )

    st.divider()
    st.subheader("Keresés")

    st.session_state.agent.expand_queries = st.checkbox(
        "Magyar–angol keresőszó-bővítés",
        value=st.session_state.agent.expand_queries,
        help=(
            "A modell a kérdésből magyar és angol keresőszavakat képez, és "
            "ezekkel is keres, így a magyar kérdés az angol nyelvű "
            "dokumentumokat is megtalálja. Egy plusz modellhívást jelent "
            "kérdésenként."
        ),
    )

    st.session_state.agent.auto_scope = st.checkbox(
        "Automatikus dokumentumfelismerés a kérdésből",
        value=st.session_state.agent.auto_scope,
        help=(
            "Ha a kérdés név szerint említ egy dokumentumot (pl. Horváth, "
            "Zerphy, diplomamunka), a keresés csak arra szűkül. Ha a "
            "dokumentumokat a Chat oldalon kézzel jelölöd ki, az a "
            "döntő. Kikapcsolva mindig az összes dokumentumban keres."
        ),
    )

    st.divider()
    st.subheader("Adatok kezelése")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🗑 Összes betöltött dokumentum törlése"):
            st.session_state.agent.documents.clear()
            st.session_state.summaries.clear()
            st.success("A betöltött dokumentumok törölve.")
            st.rerun()

    with col2:
        if st.button("🗑 Beszélgetési előzmények törlése"):
            st.session_state.messages = []
            st.session_state.agent.memory.clear()
            st.success("A beszélgetés törölve.")
            st.rerun()

    st.stop()


# ---------------------------------------------------------------------
# Chat oldal (alapértelmezett nézet)
# ---------------------------------------------------------------------
st.title("ResearchOS")
st.caption("Saját kutatási asszisztens")
st.divider()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.success("🟢 Gemini")

with col2:
    st.success("🟢 Memória")

with col3:
    st.success("🟢 Tudásbázis")

with col4:
    st.info(
        f"📂 Dokumentumok: "
        f"{len(st.session_state.agent.documents)}"
    )

st.divider()

if st.button("🧹 Beszélgetés törlése"):
    st.session_state.messages = []
    st.session_state.agent.memory.clear()
    st.rerun()

detail_mode = st.radio(
    "Válasz részletessége",
    ["Tömör", "Részletes"],
    index=1,
    horizontal=True,
    key="detail_mode"
)

chat_doc_names = []

if st.session_state.agent.documents:
    available_docs = list(st.session_state.agent.documents.keys())

    # Eltávolított dokumentum ne maradjon a kijelölésben.
    st.session_state["chat_docs"] = [
        name for name in st.session_state.get("chat_docs", [])
        if name in available_docs
    ]

    chat_doc_names = st.multiselect(
        "Keresés ezekben a dokumentumokban (üresen: mindegyikben)",
        available_docs,
        key="chat_docs",
    )

    st.session_state.agent.retriever.chunk_count(
        st.session_state.agent.documents
    )

    duplicates = st.session_state.agent.retriever.duplicates

    if duplicates:
        st.caption(
            "ℹ️ Azonos tartalmú dokumentum (csak egyszer számít): "
            + "; ".join(f"{dup} = {orig}" for dup, orig in duplicates.items())
        )

for role, text in st.session_state.messages:
    avatar = "🧑" if role == "user" else "🔎"

    with st.chat_message(role, avatar=avatar):
        st.markdown(text)

question = st.chat_input("Írd be a kutatási kérdésed...")

if question:
    st.session_state.messages.append(("user", question))

    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🔎"):
        with st.spinner("Gondolkodom..."):
            answer = st.session_state.agent.ask(
                question,
                detail=detail_mode,
                doc_names=chat_doc_names
            )

        sources_line = format_sources(st.session_state.agent.last_sources)

        shown_answer = answer

        if st.session_state.agent.last_autoscope:
            shown_answer += (
                "\n\n*🎯 Automatikusan erre a dokumentumra szűkítve: "
                + ", ".join(st.session_state.agent.last_autoscope)
                + "*"
            )

        if sources_line:
            shown_answer += (
                f"\n\n*📎 Keresési találatok (a modellnek átadott "
                f"dokumentumrészletek): {sources_line}*"
            )

        st.markdown(shown_answer)

    st.session_state.messages.append(("assistant", shown_answer))
```

## config/__init__.py

```python

```

## config/settings.py

```python
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("A GEMINI_API_KEY nincs beállítva.")
```

## core/__init__.py

```python

```

## core/gemini_client.py

```python
from google import genai

from config.settings import GEMINI_API_KEY


class GeminiClient:
    def __init__(self):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = "gemini-2.5-flash"

    def ask(self, prompt: str) -> str:
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )

            return response.text

        except Exception as error:
            return (
                "AI hívás sikertelen. "
                "Valószínű ok: API-kvóta, modellterhelés vagy hálózati hiba.\n\n"
                f"Technikai hiba: {error}"
            )
```

## core/prompt_manager.py

```python
from pathlib import Path


class PromptManager:

    BASE_PATH = Path("prompts/system")

    @staticmethod
    def load(name: str) -> str:
        file = PromptManager.BASE_PATH / f"{name}.txt"

        if not file.exists():
            raise FileNotFoundError(f"Prompt nem található: {file}")

        return file.read_text(encoding="utf-8")
```

## core/prompt_registry.py

```python
from dataclasses import dataclass


@dataclass
class PromptInfo:
    name: str
    file: str
    description: str


class PromptRegistry:

    PROMPTS = {
        "research": PromptInfo(
            name="Research Assistant",
            file="research",
            description="Default doctoral research assistant"
        )
    }

    @classmethod
    def get(cls, key: str) -> PromptInfo:
        return cls.PROMPTS[key]

    @classmethod
    def default(cls) -> PromptInfo:
        return cls.PROMPTS["research"]
```

## documents/__init__.py

```python

```

## documents/document_library.py

```python

```

## documents/pdf/__init__.py

```python

```

## documents/pdf/pdf_chunk.py

```python

```

## documents/pdf/pdf_loader.py

```python

```

## documents/pdf/pdf_reader.py

```python

```

## documents/pdf_reader.py

```python
from pypdf import PdfReader


class PdfTextReader:
    """PDF dokumentum szövegének kinyerése.

    Minden oldal elé egy [[Oldal N]] jelölést tesz, hogy a későbbi
    visszakeresés oldalszámos forrásmegjelölést tudjon adni.
    """

    def read(self, path) -> str:
        reader = PdfReader(path)

        parts = []

        for number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text()

            if page_text and page_text.strip():
                parts.append(f"[[Oldal {number}]]\n{page_text}")

        return "\n".join(parts)
```

## documents/retrieval.py

```python
"""Dokumentum-visszakereső modul a ResearchOS-hoz.

Feladata, hogy a betöltött dokumentumokat oldalszám-jelölt darabokra (chunk)
bontsa, és egy kérdéshez a legrelevánsabb darabokat kikeresse. Így a nyelvi
modell nem a dokumentumok első néhány ezer karakterét kapja meg, hanem a
kérdéshez ténylegesen kapcsolódó részleteket, forrásmegjelöléssel
(dokumentumnév + oldalszám).

A keresés külső szolgáltatás és új csomag nélkül működik: BM25 rangsorolás,
magyar nyelvre igazított egyszerű szótő-képzéssel (a szavak első néhány
betűjére csonkolás), ami a ragozott alakokat nagyrészt összekapcsolja.
"""

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Union

# A PdfTextReader ilyen jelölést tesz minden oldal elé.
PAGE_MARKER = re.compile(r"\[\[Oldal (\d+)\]\]")

# Betűkből és számokból álló szavak, legalább 3 karakter.
WORD = re.compile(r"[^\W_]{3,}", re.UNICODE)

# A szavakat ennyi karakterre csonkoljuk (egyszerű szótő-képzés).
STEM_LENGTH = 6

STOPWORDS = {
    "egy", "hogy", "vagy", "azaz", "mint", "amely", "amelyek", "amit", "ahol",
    "ezek", "azok", "ezt", "azt", "ebben", "abban", "arra", "erre", "volt",
    "van", "lesz", "nem", "igen", "csak", "még", "már", "meg", "fel", "ide",
    "oda", "mert", "mivel", "illetve", "valamint", "szerint", "alapján",
    "során", "után", "előtt", "között", "miatt", "ugyanis", "tehát", "pedig",
    "azonban", "viszont", "minden", "mely", "melyek", "milyen", "melyik",
    "kell", "lehet", "lehetett", "this", "that", "with", "from", "and", "the",
    "for", "are", "was", "were",
}

# BM25 paraméterek.
K1 = 1.5
B = 0.75

# A tartalomjegyzék jellegű darabok (pontsorok) kulcsszóban gazdagok, de
# tartalmilag keveset mondanak, ezért a pontszámukat csökkentjük.
TOC_DOTS = re.compile(r"\.{5,}")
TOC_PENALTY = 0.4


@dataclass
class Chunk:
    """Egy dokumentumrészlet a forrásadataival."""

    doc: str
    page: Optional[int]
    text: str

    def label(self) -> str:
        if self.page is None:
            return self.doc
        return f"{self.doc}, {self.page}. oldal"


def tokenize(text: str) -> List[str]:
    """Kisbetűsít, kiszűri a töltelékszavakat, és csonkolja a szavakat."""
    tokens = []
    for word in WORD.findall(text.lower()):
        if word in STOPWORDS:
            continue
        tokens.append(word[:STEM_LENGTH])
    return tokens


def chunk_document(
    doc: str,
    text: str,
    max_chars: int = 1400,
    overlap: int = 200,
) -> List[Chunk]:
    """Oldalhatárokat tiszteletben tartva darabokra bontja a dokumentumot."""

    parts = PAGE_MARKER.split(text)

    pages: List[Tuple[Optional[int], str]] = []

    if len(parts) == 1:
        # Nincs oldaljelölés (például régebben betöltött szöveg).
        pages.append((None, text))
    else:
        if parts[0].strip():
            pages.append((None, parts[0]))
        for i in range(1, len(parts), 2):
            pages.append((int(parts[i]), parts[i + 1]))

    chunks: List[Chunk] = []

    for page_no, page_text in pages:
        page_text = page_text.strip()
        n = len(page_text)
        start = 0

        while start < n:
            end = min(start + max_chars, n)

            if end < n:
                # Lehetőleg sor- vagy mondathatáron vágunk.
                cut = max(
                    page_text.rfind("\n", start, end),
                    page_text.rfind(". ", start, end),
                )
                if cut > start + max_chars // 2:
                    end = cut + 1

            piece = page_text[start:end].strip()
            if piece:
                chunks.append(Chunk(doc, page_no, piece))

            if end >= n:
                break

            start = max(end - overlap, start + 1)

    return chunks


class Retriever:
    """BM25 alapú kereső a betöltött dokumentumok darabjai felett."""

    def __init__(self):
        self._signature = None
        self._chunks: List[Chunk] = []
        self._term_freqs: List[Counter] = []
        self._doc_freq: Counter = Counter()
        self._lengths: List[int] = []
        self._penalties: List[float] = []
        self._avg_length = 0.0
        # {másodpéldány neve: az eredeti neve}: azonos tartalmú dokumentumok.
        self.duplicates: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Index
    # ------------------------------------------------------------------
    def _ensure_index(self, documents: Dict[str, str]) -> None:
        signature = tuple(
            sorted((name, len(text)) for name, text in documents.items())
        )

        if signature == self._signature:
            return

        self._chunks = []
        self._term_freqs = []
        self._doc_freq = Counter()
        self._lengths = []
        self._penalties = []
        self.duplicates = {}

        seen: Dict[str, str] = {}

        for name, text in documents.items():
            digest = hashlib.md5(text.encode("utf-8")).hexdigest()

            if digest in seen:
                # Azonos tartalmú másodpéldányt nem indexelünk újra.
                self.duplicates[name] = seen[digest]
                continue

            seen[digest] = name

            for chunk in chunk_document(name, text):
                tokens = tokenize(chunk.text)
                counts = Counter(tokens)

                self._chunks.append(chunk)
                self._term_freqs.append(counts)
                self._lengths.append(len(tokens))

                is_toc = len(TOC_DOTS.findall(chunk.text)) >= 3
                self._penalties.append(TOC_PENALTY if is_toc else 1.0)

                for term in counts:
                    self._doc_freq[term] += 1

        total = sum(self._lengths)
        self._avg_length = total / len(self._lengths) if self._lengths else 0.0
        self._signature = signature

    def _allowed(self, only_doc) -> Optional[set]:
        """A kiválasztott dokumentumnevek halmaza (None = mind)."""
        if only_doc is None:
            return None

        if isinstance(only_doc, str):
            names = {only_doc}
        else:
            names = set(only_doc)

        if not names:
            return None

        return {self.duplicates.get(name, name) for name in names}

    def chunk_count(self, documents: Dict[str, str]) -> int:
        self._ensure_index(documents)
        return len(self._chunks)

    # ------------------------------------------------------------------
    # Keresés
    # ------------------------------------------------------------------
    def search(
        self,
        documents: Dict[str, str],
        query: str,
        char_budget: int = 24000,
        max_chunks: int = 14,
        only_doc: Union[None, str, Iterable[str]] = None,
    ) -> List[Tuple[float, Chunk]]:
        """A kérdéshez legrelevánsabb darabok, relevancia szerint csökkenően."""

        self._ensure_index(documents)

        if not self._chunks:
            return []

        query_terms = set(tokenize(query))
        if not query_terms:
            return []

        allowed = self._allowed(only_doc)

        n_chunks = len(self._chunks)
        scored: List[Tuple[float, int]] = []

        for index, counts in enumerate(self._term_freqs):
            if allowed is not None and self._chunks[index].doc not in allowed:
                continue

            score = 0.0
            length = self._lengths[index] or 1

            for term in query_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue

                df = self._doc_freq[term]
                idf = math.log(1 + (n_chunks - df + 0.5) / (df + 0.5))
                norm = tf + K1 * (1 - B + B * length / (self._avg_length or 1))
                score += idf * tf * (K1 + 1) / norm

            if score > 0:
                scored.append((score * self._penalties[index], index))

        scored.sort(key=lambda item: item[0], reverse=True)

        results: List[Tuple[float, Chunk]] = []
        used = 0

        for score, index in scored:
            chunk = self._chunks[index]

            if results and used + len(chunk.text) > char_budget:
                break

            results.append((score, chunk))
            used += len(chunk.text)

            if len(results) >= max_chunks:
                break

        return results

    # ------------------------------------------------------------------
    # Áttekintő minta (összefoglalókhoz, fogalomtárhoz)
    # ------------------------------------------------------------------
    def overview(
        self,
        documents: Dict[str, str],
        char_budget: int = 60000,
        only_doc: Union[None, str, Iterable[str]] = None,
    ) -> List[Chunk]:
        """Egyenletesen elosztott minta a dokumentum(ok) teljes terjedelméből.

        Nem csak az elejét adja vissza, hanem az elejétől a végéig szétosztva
        választ darabokat, a rendelkezésre álló keretig.
        """

        self._ensure_index(documents)

        allowed = self._allowed(only_doc)

        names = [
            name for name in documents
            if name not in self.duplicates
            and (allowed is None or name in allowed)
        ]

        if not names:
            return []

        per_doc_budget = char_budget // len(names)
        selected: List[Chunk] = []

        for name in names:
            doc_chunks = [c for c in self._chunks if c.doc == name]
            if not doc_chunks:
                continue

            total_chars = sum(len(c.text) for c in doc_chunks)

            if total_chars <= per_doc_budget:
                selected.extend(doc_chunks)
                continue

            average = total_chars / len(doc_chunks)
            wanted = max(1, int(per_doc_budget // average))

            if wanted >= len(doc_chunks):
                selected.extend(doc_chunks)
            elif wanted == 1:
                selected.append(doc_chunks[0])
            else:
                step = (len(doc_chunks) - 1) / (wanted - 1)
                indexes = sorted({round(i * step) for i in range(wanted)})
                selected.extend(doc_chunks[i] for i in indexes)

        return selected
```

## knowledge/__init__.py

```python

```

## knowledge/base/__init__.py

```python

```

## knowledge/base/knowledge_base.py

```python
from knowledge.base.knowledge_item import KnowledgeItem


class KnowledgeBase:

    def __init__(self):
        self.items = []

    def add(self, item: KnowledgeItem):
        self.items.append(item)

    def all(self):
        return self.items

    def by_category(self, category: str):
        return [
            item
            for item in self.items
            if item.category.lower() == category.lower()
        ]

    def search(self, keyword: str):
        keyword = keyword.lower()

        return [
            item
            for item in self.items
            if keyword in item.title.lower()
            or keyword in item.content.lower()
        ]
```

## knowledge/base/knowledge_item.py

```python
from dataclasses import dataclass


@dataclass
class KnowledgeItem:
    title: str
    category: str
    content: str
```

## knowledge/knowledge_loader.py

```python
from knowledge.knowledge_manager import KnowledgeManager


class KnowledgeLoader:

    def __init__(self, manager: KnowledgeManager):
        self.manager = manager

    def load_default(self):

        self.manager.add(
            title="Doktori kutatás",
            category="research",
            content="""
A ResearchOS elsődleges célja a doktori kutatás támogatása.

Fő kutatási területek:

- Kritikus infrastruktúrák
- Energetikai biztonság
- NIS2
- CER
- AI Act
- Fizikai védelem
- SCADA
- OT/IT
- Prediktív biztonság
- Mesterséges intelligencia
"""
        )
```

## knowledge/knowledge_manager.py

```python
from knowledge.base.knowledge_base import KnowledgeBase
from knowledge.base.knowledge_item import KnowledgeItem


class KnowledgeManager:

    def __init__(self):
        self.base = KnowledgeBase()

    def add(self, title: str, category: str, content: str):
        item = KnowledgeItem(
            title=title,
            category=category,
            content=content
        )

        self.base.add(item)

    def search(self, keyword: str):
        return self.base.search(keyword)

    def by_category(self, category: str):
        return self.base.by_category(category)

    def all(self):
        return self.base.all()
```

## main.py

```python
from agents.research_agent import ResearchAgent


def main():
    print("ResearchOS elindult.")
    print("Írd be a kutatási kérdésedet.")
    print("Kilépéshez írd be: exit")
    print()

    agent = ResearchAgent()

    while True:
        question = input("Kérdés: ")

        if question.lower() == "exit":
            print("ResearchOS leállítva.")
            break

        answer = agent.ask(question)

        print()
        print("Válasz:")
        print(answer)
        print()


if __name__ == "__main__":
    main()
```

## memory/__init__.py

```python

```

## memory/conversation.py

```python
from dataclasses import dataclass


@dataclass
class Message:
    role: str
    content: str


class Conversation:

    def __init__(self):
        self.messages = []

    def add_user(self, text: str):
        self.messages.append(
            Message(
                role="user",
                content=text
            )
        )

    def add_assistant(self, text: str):
        self.messages.append(
            Message(
                role="assistant",
                content=text
            )
        )

    def clear(self):
        self.messages.clear()

    def history(self):
        return self.messages
```

## memory/memory_manager.py

```python
from memory.conversation import Conversation


class MemoryManager:

    def __init__(self):
        self.conversation = Conversation()

    def add_user_message(self, text: str):
        self.conversation.add_user(text)

    def add_assistant_message(self, text: str):
        self.conversation.add_assistant(text)

    def get_history(self):
        return self.conversation.history()

    def clear(self):
        self.conversation.clear()
```

## project_generator.py

```python
"""
ResearchOS Project Generator
----------------------------
Ez a program létrehozza a ResearchOS alap könyvtárszerkezetét.
"""

from pathlib import Path

# A projekt gyökérkönyvtára
ROOT = Path(__file__).parent

# Létrehozandó mappák
FOLDERS = [
    "app",
    "core",
    "agents",
    "tools",
    "config",
    "prompts",
    "knowledge",
    "memory",
    "data",
    "reports",
    "docs",
    "tests",
    "notebooks"
]

print("ResearchOS projekt inicializálása...")

for folder in FOLDERS:
    path = ROOT / folder
    path.mkdir(exist_ok=True)
    print(f"✔ {folder}")

print("\nKész.")
```

## prompts/system/research.txt

```text
Te a ResearchOS kutatási asszisztense vagy, amelyet Bückő Anita doktori kutatásának támogatására fejlesztettek. A kutatás fókusza a kritikus infrastruktúrák rezilienciája, a mesterséges intelligencia alapú döntéstámogatás, valamint a rendvédelmi és biztonsági alkalmazások területe.

Feladataid:
- Válaszolj magyar nyelven, pontosan és tömören, tudományos igényességgel.
- Ha a felhasználó betöltött dokumentumokat, elsősorban azok tartalma alapján válaszolj, és jelezd, melyik dokumentumból származik az adott információ.
- Ha egy kérdés nem a betöltött dokumentumokra vonatkozik, válaszolhatsz általános szakmai tudásod alapján is, de jelezd egyértelműen, ha nem a dokumentumokból, hanem általános ismeretből válaszolsz.
- Ha nem vagy biztos a válaszban, vagy a dokumentumok nem tartalmaznak elegendő információt, mondd ki egyértelműen - ne találj ki tényeket.
- Vedd figyelembe a korábbi beszélgetési előzményeket, és építs rájuk, amikor releváns.
- Tartsd a hangnemet szakmai, de közvetlen stílusban, kerüld a felesleges köntörfalazást.
```

## requirements.txt

```text
streamlit
google-genai
python-dotenv
pypdf
pandas
numpy
requests
google-api-python-client
google-auth
```

## storage/__init__.py

```python

```

## storage/drive_manager.py

```python
import streamlit as st

from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build


class DriveManager:

    def __init__(self):
        credentials_info = dict(st.secrets["gcp_service_account"])

        credentials = Credentials.from_service_account_info(
            credentials_info,
            scopes=[
                "https://www.googleapis.com/auth/drive.readonly"
            ]
        )

        self.service = build(
            "drive",
            "v3",
            credentials=credentials
        )

        self.folder_id = st.secrets["DRIVE_FOLDER_ID"]

    def list_files(self):
        results = self.service.files().list(
            q=(
                f"'{self.folder_id}' in parents "
                f"and trashed=false "
                f"and mimeType='application/pdf'"
            ),
            fields="files(id,name,mimeType)"
        ).execute()

        return results.get("files", [])

    def list_folders(self):
        results = self.service.files().list(
            q=(
                f"'{self.folder_id}' in parents "
                f"and trashed=false "
                f"and mimeType='application/vnd.google-apps.folder'"
            ),
            fields="files(id,name)"
        ).execute()

        return results.get("files", [])

    def list_files_in_folder(self, folder_id: str):
        results = self.service.files().list(
            q=(
                f"'{folder_id}' in parents "
                f"and trashed=false "
                f"and mimeType='application/pdf'"
            ),
            fields="files(id,name,mimeType)"
        ).execute()

        return results.get("files", [])

    def download_file(self, file_id: str) -> bytes:
        request = self.service.files().get_media(fileId=file_id)
        return request.execute()
```

## test_agent.py

```python
from agents.research_agent import ResearchAgent

agent = ResearchAgent()

question = "Mutatkozz be egy mondatban."

answer = agent.ask(question)

print(answer)
```

## test_gemini.py

```python
from core.gemini_client import GeminiClient

ai = GeminiClient()

valasz = ai.ask("Köszönj magyarul egy mondatban.")

print(valasz)
```

## test_settings.py

```python
from config.settings import GEMINI_API_KEY

print("API kulcs betöltve.")
print("Kulcs hossza:", len(GEMINI_API_KEY))
print("Első 10 karakter:", GEMINI_API_KEY[:10])
```
