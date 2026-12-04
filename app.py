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