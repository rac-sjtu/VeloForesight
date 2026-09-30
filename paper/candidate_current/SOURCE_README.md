# VeloForesight ICLR 2027 Revision 5.4.1 reconciliation source

This archive contains the anonymous LaTeX source, generated tables, and the figures used by the paper. From the `paper/` directory, use the included ICLR 2027 style files and run a clean `pdfLaTeX -> BibTeX -> pdfLaTeX -> pdfLaTeX -> pdfLaTeX` build. No XeLaTeX or Tectonic build is required or recommended.

The source package contains no experiment payload, checkpoint, video, local path, remote endpoint, or credential. Machine-readable evidence and replay scripts are provided separately in the anonymous supplement ZIP.

The manuscript uses the unmodified official ICLR 2027 page geometry. Main text and the AI-use disclosure occupy pages 1--9; references begin on page 10; appendices follow the references.

Revision 5.4.1 standardizes FULL946 reporting on one estimand: all point estimates weight the 946 occurrence IDs equally. Confidence intervals resample 944 exact prompt-text clusters, retain every occurrence in each selected cluster, and recompute the occurrence-weighted paired difference. Wan timing is limited to the verified 56-prompt matched subset; Hunyuan timing is an indicative four-prompt matched measurement after one excluded warm-up. Neither is FULL946 timing. The frozen method, schedules, metrics, and experimental results are unchanged from Revision 5.4.
