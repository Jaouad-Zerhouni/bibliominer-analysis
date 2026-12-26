"""A small cleaned corpus made of the cases the parsers must get right.

Foreign-language keywords and titles, raw Scopus references and affiliations
next to reconciled and labelled ones, documents without EID or DOI, author
columns of different lengths, doubled quotes. The R parity tests read it with
both packages (`tests/testthat/fixtures/edge_cases.csv`).

    python tools/make_edge_corpus.py
"""
from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "tests" / "testthat" / "fixtures" / "edge_cases.csv"

COLUMNS = ["Authors", "Author full names", "Author(s) ID", "Title", "Year", "Source title",
           "Cited by", "DOI", "Link", "Affiliations", "Authors with affiliations", "Abstract",
           "Author Keywords", "Index Keywords", "References", "Correspondence Address",
           "Language of Original Document", "Document Type", "Publication Stage",
           "Open Access", "Source", "EID", "Databases"]

LAB_A = ("subparent: Software Engineering Group, parent 1: Polytechnic University of Meknes, "
         "city: Meknes, region: Fes-Meknes, country: Morocco")
LAB_B = ("subparent: School of Computing, parent 1: Royal University of Rabat, "
         "parent 2: CNRS, city: Rabat, country: Morocco")
LAB_C = "parent 1: Universidad de Murcia, city: Murcia, country: Spain"
LAB_K = "parent 1: Korea University, city: Seoul, country: Korea, Republic of"

ROWS = [
    {  # labelled, two affiliations for one author, reconciled references
        "Authors": "1:Varela A.; 2:Okafor M.; 3:El Tazari N.",
        "Author full names": "1:Varela, Ana (59990000001); 2:Okafor, Malik (59990000002); "
                             "3:El Tazari, Nora (59990000004)",
        "Author(s) ID": "1:59990000001; 2:59990000002; 3:59990000004",
        "Title": "Support vector machines (SVMs) for software effort estimation",
        "Year": "2021", "Source title": "Information and Software Technology", "Cited by": "12",
        "DOI": "10.5555/edge.1", "Affiliations": "; ".join([LAB_A, LAB_B, LAB_C]),
        "Authors with affiliations": f"Varela A., {LAB_A}; [2 affiliations] Okafor M., {LAB_B}, "
                                     f"{LAB_C}; El Tazari N., {LAB_C}",
        "Abstract": "We study support vector machines (SVMs) and support vector machines (SVM) "
                    "in software effort estimation (SEE) and software effort estimation (SEE).",
        "Author Keywords": "Support vector machine (SVM); SVMs; Software effort estimation; "
                           "support-vector machines; Case-based reasoning",
        "References": "ref1 | 10.1016/j.infsof.2019.01.001 | 2019 | Lane, Moss | "
                      "A guided tour of tree ensembles; ref2 |  | 2015 | Ali A. | "
                      "On \"Software engineering\"; ref3 | broken",
        "Language of Original Document": "English", "Document Type": "Article",
        "Open Access": "All Open Access; Gold Open Access", "Source": "Scopus",
        "Databases": "Scopus; Web of Science",
        "EID": "2-s2.0-85000000001",
        "Correspondence Address": "A. Varela; Polytechnic University of Meknes, Meknes, "
                                  "Morocco; email: a@example.org",
    },
    {  # Chinese title and keywords, raw affiliations, raw references
        "Authors": "1:Wang Z.; 2:Li X.",
        "Author full names": "1:Wang, Zhi (59990000010); 2:Li, Xiao (59990000011)",
        "Author(s) ID": "1:59990000010; 2:59990000011",
        "Title": "Deep learning for software defect prediction; [基于深度学习的软件缺陷预测]",
        "Year": "2020", "Source title": "Journal of Software", "Cited by": "",
        "DOI": "10.5555/edge.2",
        "Affiliations": "College of Computer Science, Lanzhou University, Lanzhou, China; "
                        "Institute of Software, Chinese Academy of Sciences, Beijing, China",
        "Authors with affiliations": "Wang Z., College of Computer Science, Lanzhou University, "
                                     "Lanzhou, China; Li X., Institute of Software, Chinese "
                                     "Academy of Sciences, Beijing, China",
        "Abstract": "Software defect prediction with deep neural networks on open-source projects.",
        "Author Keywords": "软件缺陷预测; defect prediction; deep learning; 深度学习",
        "References": "Ali A.; Brandt C., A systematic literature review of defect prediction, "
                      "Journal of Systems, 31, (2019); Chen Y., Transfer learning, Software, 12, pp. 1-9, "
                      "(2017), 10.1000/xyz.123.",
        "Language of Original Document": "Chinese", "Document Type": "Article",
        "Source": "Scopus", "EID": "2-s2.0-85000000002", "Databases": "Scopus",
    },
    {  # French keywords, Spanish document, no EID: identified by its DOI
        "Authors": "1:Martínez-Olmo J.L.; 2:Durand P.",
        "Author full names": "1:Martínez-Olmo, José Luis (59990000020); 2:Durand, Paul",
        "Author(s) ID": "1:59990000020",
        "Title": "Aprendizaje automático en la ingeniería del software",
        "Year": "2022", "Source title": "Information and Software Technology", "Cited by": "3",
        "DOI": "10.5555/edge.3", "Affiliations": LAB_C + "; " + LAB_K,
        "Authors with affiliations": f"Martínez-Olmo J.L., {LAB_C}; Durand P., {LAB_K}",
        "Abstract": "Machine learning in software engineering: software effort estimation and case-based reasoning.",
        "Author Keywords": "apprentissage automatique; Paracetamol; estimation de l'effort; Case-based reasoning",
        "Language of Original Document": "Spanish; French", "Document Type": "Review",
        "Source": "Scopus", "EID": "",
    },
    {  # no EID, no DOI: identified by its title; author columns of different lengths
        "Authors": "1:Martinez-Olmo J.L.; 2:Okafor M.; 3:Zhang X.",
        "Author full names": "Martinez-Olmo, J.L. (59990000020); Zhang, X.",
        "Author(s) ID": "59990000020; 59990000002",
        "Title": "Effort estimation (COCOMO) with SVM models",
        "Year": "2023.0", "Source title": "Journal of Systems and Software", "Cited by": "x",
        "DOI": "", "Affiliations": LAB_A,
        "Authors with affiliations": f"Martinez-Olmo J.L., {LAB_A}; Okafor M., {LAB_A}",
        "Abstract": "Effort estimation with support vector machines (SVM) in industry.",
        "Author Keywords": "Effort estimation (COCOMO); SVM; machine learning; Machine Learning",
        "Language of Original Document": "", "Document Type": "Conference Paper",
        "Publication Stage": "Article in press", "Source": "Web of Science", "EID": "",
        "Databases": "Web of Science",
    },
    {  # an independent researcher, a virtual site, empty keywords
        "Authors": "1:Zhang X.",
        "Author full names": "1:Zhang, Xu",
        "Author(s) ID": "",
        "Title": "Machine learning for software effort estimation",
        "Year": "2024", "Source title": "Expert Systems with Applications", "Cited by": "0",
        "DOI": "10.5555/edge.5",
        "Affiliations": "parent 1: Independent researcher, site: virtual, country: France",
        "Authors with affiliations": "Zhang X., parent 1: Independent researcher, "
                                     "site: virtual, country: France",
        "Abstract": "Machine learning (ML) models of software effort estimation (SEE).",
        "Author Keywords": "",
        "Language of Original Document": "English", "Document Type": "Article",
        "Source": "Scopus", "EID": "2-s2.0-85000000005",
    },
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for row in ROWS:
            w.writerow({c: row.get(c, "") for c in COLUMNS})
    print(f"{len(ROWS)} documents written to {OUT}")


if __name__ == "__main__":
    main()
