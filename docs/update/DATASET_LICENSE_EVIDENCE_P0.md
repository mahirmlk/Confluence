# P0 dataset license evidence

**Audit date:** 2026-11-29
**Scope:** 25 entries in the bundled dataset registry, raw assets, and their derived copies.
**Decision standard:** A source page or license file is evidence for the named source/version only. It does not prove that a repository CSV is that exact source/version. No license is inferred from the `sklearn`/`kaggle` label, public availability, a software repository license, or a Kaggle mirror without an asset match. This is a provenance audit, not legal advice.

## Executive result

No bundled entry currently has end-to-end verified provenance: the registry has no upstream version, retrieval record, source checksum, license URL, or attribution, and raw asset hashes cannot be matched to publisher downloads in the repository. Therefore **none of the bundled assets is cleared for redistribution from this audit alone**. Where authoritative source evidence is available below, it records terms applicable only if the local file is confirmed to be that source release.

The previous catalog declarations (`Public Domain`, `CC0`, `DbCL-1.0`) remain unverified. The scikit-learn documentation identifies its dataset sources but does not license data uniformly. Kaggle itself makes dataset owners select a license; public visibility is not a license grant ([Kaggle dataset documentation](https://www.kaggle.com/docs/datasets)).

## Registry evidence

| Registry ID(s) | Publisher/source evidence and exact terms found | Attribution / redistribution finding | Local asset match and release decision |
|---|---|---|---|
| `iris`, `iris-full` | scikit-learn documents its Iris copy and warns it differs from UCI Iris (two incorrect data points in the UCI copy); [scikit-learn toy datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html). The page states no data license. | No dataset license or attribution terms established for the sklearn-distributed copy. | **Unverified; block bundled redistribution** until exact sklearn data artifact terms and checksum are recorded. Do not substitute UCI CC BY 4.0 terms: it is not the same copy. |
| `wine`, `wine-full` | sklearn says the Wine dataset is copied from UCI; [UCI Wine](https://archive.ics.uci.edu/dataset/109/winedataset) lists **CC BY 4.0** and DOI `10.24432/C5PC7J`. | If the asset is that UCI version, the UCI page says sharing and adaptation are allowed for any purpose with appropriate credit. CC BY 4.0 grants rights to reproduce/share and adapt/share the licensed material; attribution must retain supplied creator and license notices/links, identify modifications, and link the license ([CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode)). Suggested citation: Aeberhard & Forina, DOI above. | **Identity/version unverified; block pending source checksum match and citation metadata.** sklearn source page alone does not state this license. |
| `breast-cancer`, `breast-cancer-full` | sklearn says this is the UCI Wisconsin Diagnostic Breast Cancer data; [UCI WDBC](https://archive.ics.uci.edu/dataset/17/breast%2Bcancer) lists **CC BY 4.0**, DOI `10.24432/C5DW2B`. | If matched to the UCI version, credit Wolberg et al./dataset DOI, link CC BY 4.0, and identify modifications. | **Identity/version unverified; block pending checksum and attribution record.** |
| `digits-2d`, `digits-full` | sklearn says its digits are from UCI Optical Recognition; [UCI Optical Recognition](https://archive.ics.uci.edu/dataset/80/optical%2Brecognit) lists **CC BY 4.0**, DOI `10.24432/C50P49`. The 2D entry is further projected data. | For matching original data, cite Alpaydin & Kaynak/DOI, link license, and identify adaptation. For `digits-2d`, document the projection as a modification. | **Source version and derived transformation lineage unverified; block pending match.** |
| `california-housing`, `california-housing-full` | sklearn identifies the source as StatLib `houses.zip`; [sklearn real-world datasets](https://scikit-learn.org/stable/datasets/real_world.html). The linked StatLib source does not provide an explicit license/redistribution grant. | No terms or required attribution sufficient to establish redistribution rights found. A sklearn package/software license does not grant rights in this external data. | **Unverified / no license located; block.** |
| `diabetes`, `diabetes-full` | sklearn's loader documentation identifies the source as [Boos's diabetes data page](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html); sklearn's dataset docs provide no data license. | No explicit license / redistribution grant located in the primary source evidence reviewed. | **Unverified; block pending a data-specific grant and exact artifact match.** |
| `titanic` | Registry labels Kaggle and `DbCL-1.0`; local raw filename is `train_and_test2.csv`. The official [Kaggle Titanic competition data page](https://www.kaggle.com/competitions/titanic/data) labels data **“Subject to Competition Rules”**. No evidence ties this combined file to a named dataset version or the precise DbCL text. | Competition rules control; a DbCL-1.0 metadata string is not proof the competition files can be redistributed. | **Restricted / unresolved; block bundling.** Need identify exact owner/source, rules/license version, and authorization or replace with a permitted dataset. |
| `penguins` | The Palmer Penguins project documentation says the data are **CC0** in accordance with Palmer Station LTER data policy; [palmerpenguins project documentation](https://cran.r-project.org/web/packages/palmerpenguins/palmerpenguins.pdf). Project citation is Horst, Hill & Gorman (2020), DOI [10.5281/zenodo.3960218](https://doi.org/10.5281/zenodo.3960218). | CC0 waives copyright/database rights to the extent possible; authors recommend citing the project/paper and source records. | **Likely source family only; local raw file is a Kaggle-labeled copy and exact version/hash is unverified. Block until checked against the project release and record citation.** |
| `heart-disease` | Candidate page is [Kaggle Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) (David Lapp). No primary license grant was surfaced/verified for the exact local file; raw `heart.csv` is a 1025-row derivative/merged copy, not established as an original UCI artifact. | No license established. Do not use license of the scikit-learn package, unrelated Kaggle notebooks, or the underlying Cleveland source to license this derivative. | **Unverified; block.** Need exact publisher version, source lineage, license, and checksum; also review the claimed source composition. |
| `adult-income` | Local file is likely a cleaned Adult Census Income copy. Official [UCI Adult](https://www.archive.ics.uci.edu/dataset/2/adult) lists **CC BY 4.0**, DOI `10.24432/C5XW20`. A Kaggle UCI ML listing has also represented the dataset as **CC0: Public Domain** ([listing](https://www.kaggle.com/datasets/uciml/adult-census-income)); this conflicts with current UCI terms. | If sourced from current UCI release, credit Becker & Kohavi/dataset DOI, link CC BY 4.0, and identify cleaning. Do not assume the Kaggle CC0 declaration overrides the data originator's terms. | **Conflict plus no version/hash match; block until the exact source version and rights chain are resolved.** |
| `mushroom` | [UCI Mushroom](https://archive.ics.uci.edu/dataset/73/mushroomDATA) lists **CC BY 4.0**, DOI `10.24432/C5959T`. | If the local file matches, attribution to the UCI dataset, DOI, and CC BY 4.0 link required; note preprocessing. | **Likely source family; raw Kaggle copy is not matched to the UCI release; block pending checksum and lineage.** |
| `wine-quality` | [UCI Wine Quality](https://www.archive.ics.uci.edu/dataset/186/wine%2Bquality) lists **CC BY 4.0**, DOI `10.24432/C56S3T`. | Credit Cortez et al./UCI DOI, link license, and state if red/white files were filtered or combined. | **Likely source family; local red-wine file and derived binary labels not tied to exact source/version; block pending match.** |
| `california-housing-kaggle` | Local `housing.csv` appears to be a mirror of the California Housing Prices table (20,640 rows); likely Kaggle page [California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices). The upstream sklearn/StatLib dataset source has no license located. Kaggle mirror identity and license cannot establish rights in underlying StatLib material. | No authoritative redistribution grant for the underlying data established. | **Unverified; block.** Need lawful source/license for underlying data and exact file/version proof. |
| `diabetes-kaggle` | Local `diabetes.csv` has the shape/content family of the Pima Indians Diabetes Database. The original [Kaggle UCI ML Pima listing](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) version 1 records CC0, citing Smith et al. (1988), and identifies NIDDK as the data origin. Kaggle states owners select the license; this is an uploader declaration, not proof that NIDDK granted rights. | Kaggle listing says CC0; originator grant/authority not independently established in primary source reviewed. Dataset contains sensitive health records; avoid implying clinical validity. Citation: Smith et al. (1988), SCAMC Proceedings, pp. 261–265. | **Candidate identity/CC0 listing evidence only; rights authority and local file hash/version unverified; block pending documented authorization and exact match.** |
| `insurance` | Likely 1,338-row “Medical Cost Personal Dataset,” candidate [Kaggle source](https://www.kaggle.com/datasets/mirichoi0218/insurance). The page’s exact license and uploader-authority terms were not verifiable in this audit. | No license/attribution terms confirmed. | **Unverified; block.** Capture exact Kaggle card/version and confirm rights in underlying data. |
| `concrete` | [UCI Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete-compressive-strength) lists **CC BY 4.0**, DOI `10.24432/C5PK67`. | If matched, cite Yeh/DOI and provide license link plus modification note. | **Likely UCI source family; Kaggle-labeled raw file not checksum-matched; block pending match.** |
| `mall-customers` | Candidate [Kaggle Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) declares **“Other (specified in description)”**, says sourced from Udemy’s Machine Learning A-Z course, and does not specify a clear license grant in the description. | “Other” is not a usable license statement. Udemy attribution/course acknowledgement does not establish redistribution permission. | **Unverified; block.** Obtain an explicit grant from the data owner/rightsholder or replace. |
| `wholesale-customers` | [UCI Wholesale Customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers) lists **CC BY 4.0**, DOI `10.24432/C5030X`. | If matched, cite Cardoso/DOI, link CC BY 4.0, and identify modifications. | **Likely UCI source family; local Kaggle-labeled file not checksum-matched; block pending match.** |
| `seeds` | [UCI Seeds](https://archive.ics.uci.edu/dataset/236/seeds) lists **CC BY 4.0**, DOI `10.24432/C5H30K`. | If matched, cite Charytanowicz et al./DOI, link CC BY 4.0, and identify modifications. | **Likely UCI source family; local Kaggle-labeled file not checksum-matched; block pending match.** |

The entries above cover all 25 registry IDs: 12 scikit-learn entries (including paired reduced/full aliases) and 13 Kaggle-labeled entries. For the UCI datasets, the official UCI license pages grant CC BY 4.0 for the dataset hosted at that URL. This audit does not conclude that any similarly named Kaggle or sklearn copy is byte-for-byte or version-for-version that asset.

## Local asset fingerprints and missing evidence

SHA-256 fingerprints for the 13 raw and 13 preprocessed repository CSVs are recorded below. These fingerprints identify repository files only; **they are not upstream checksums and do not establish provenance or rights**. Registry metadata currently has none of these hashes and no source version/retrieval date. `backend/app/datasets/preprocess.py` documents transformations, but no source-to-output lineage manifest ties them to upstream releases.

| Repository-relative file | Local SHA-256 |
|---|---|
| `backend/app/datasets/data/raw/classification/adult-income/adult.csv` | `250E154ED75714AE57A564926D66C6319CD6AAC1BCD32774CC76841A88D74E53` |
| `backend/app/datasets/data/raw/classification/heart-disease/heart.csv` | `DDB2996B2F4DB2E00AAD13F4518200179FF69F79093838E3C21FFA672EBEC0F1` |
| `backend/app/datasets/data/raw/classification/mushroom/mushrooms.csv` | `F0284C7A4210C4B0793713DE9C45841D66F9BB27F6408F8BFEDB6B34E6D6F53C` |
| `backend/app/datasets/data/raw/classification/penguins/penguins.csv` | `6F3F26C3B214CA8C8155E7A58D0083F7F85808A4A5D9EC87791B58D0172B555E` |
| `backend/app/datasets/data/raw/classification/titanic/train_and_test2.csv` | `5C3C684032FA169DCC8B4853E06A9A5296FBB2F1B8061A5527710C418F5FEAC4` |
| `backend/app/datasets/data/raw/classification/wine-quality/winequality-red.csv` | `D6A0D9BD24806944818795F22500C46CB6424CBFF517AACDA36595D3ED9B2DAA` |
| `backend/app/datasets/data/raw/clustering/mall-customers/Mall_Customers.csv` | `293887B3A8DE822AFA42629D01C2679006ADCC8269890B19EBA1FF8AB4A49075` |
| `backend/app/datasets/data/raw/clustering/seeds/seeds.csv` | `8748E7A00D18F93E48E4BC73435AB5EDEA98F5FA0FFA0A8E871330CBFD3259F5` |
| `backend/app/datasets/data/raw/clustering/wholesale-customers/Wholesale customers data.csv` | `C3D018C643565B85CEE733C4A2AC76DD76E080E857CB23F0CCFCC2E15A6C17EF` |
| `backend/app/datasets/data/raw/regression/california-housing/housing.csv` | `8A3727F4CF54AC1A327F69B1D5B4DB54C5834EA81C6E4EFC0D163300022A685E` |
| `backend/app/datasets/data/raw/regression/concrete/concrete_data.csv` | `760F99240F86420E1333863B9FFC1E96E32E7A1B3B08D68CA906F7B748FBB29B` |
| `backend/app/datasets/data/raw/regression/diabetes-kaggle/diabetes.csv` | `D765AA828A47E8D3BA2F4DE925891BE77803FD0E9568D7C213CDF10C8E83D0B2` |
| `backend/app/datasets/data/raw/regression/insurance/insurance.csv` | `388EFF679557D08AC19F463D025DE5E0B4ADC482537C8456D19934D78621FD47` |
| `backend/app/datasets/data/preprocessed/classification/adult_income.csv` | `4A84EDE87B5FFF5A22062D43496E49C67C2828102527D50CA63B46F3A6FECAA6` |
| `backend/app/datasets/data/preprocessed/classification/heart_disease.csv` | `9772D9699ECE49A24369EF876CD65189C648D7060B512650D9CC7AEEC5315CD9` |
| `backend/app/datasets/data/preprocessed/classification/mushroom.csv` | `9E77D33FC97630D0B595DC43BBB147D4F33FA7CD0B04045D987598965F11F6AF` |
| `backend/app/datasets/data/preprocessed/classification/penguins.csv` | `B26EA148CCF5718BCE05A30CF12FF6DE82725591296A4ECDC6C9D9D047C2F601` |
| `backend/app/datasets/data/preprocessed/classification/titanic.csv` | `FF6282FA43199E9D6DB8B0F4DF0A8107403FCE755BD48B0B49FF557CB548FEF7` |
| `backend/app/datasets/data/preprocessed/classification/wine_quality.csv` | `BD75EA5BBF69384FA28C9E438FBC3D0F43382D97C115499FE5165D18037E510F` |
| `backend/app/datasets/data/preprocessed/clustering/mall_customers.csv` | `31E8BDBF811CA0931D4B97C926CE095DB6F4D8F994603F65D0EB4684FEC62AA0` |
| `backend/app/datasets/data/preprocessed/clustering/seeds.csv` | `E662D2AF53DC7B224F84CEFA82E93D8DA814FE7A94C7B938EAF079DC94E2BD03` |
| `backend/app/datasets/data/preprocessed/clustering/wholesale_customers.csv` | `3315BD9B0A8ED986185E231D4D0212FC7A6344F66DC76F2884390285E86AA548` |
| `backend/app/datasets/data/preprocessed/regression/california_housing.csv` | `3FD27D38FAF1B743E6705B0C367AA48E7855BD7C00F020A5EE95FC2AB75B3090` |
| `backend/app/datasets/data/preprocessed/regression/concrete.csv` | `5E126845A99571DFFCA3304FE2B448E986C07D328B725BECF01ABAF488C8563F` |
| `backend/app/datasets/data/preprocessed/regression/diabetes.csv` | `33B91922887F26D2A6075DA06FD3B072A0A213BE15EE25519F8D7F16BB7B8D62` |
| `backend/app/datasets/data/preprocessed/regression/insurance.csv` | `372F8FC09F6C93ED88E6D2E7C341859322DD0652E0692818DC4031081991E04C` |

For each asset still under consideration, record the publisher download URL, revision/version and retrieval date; store upstream and local SHA-256; document transformation parameters and output hash; store the exact license artifact and required attribution; and have the owner confirm a rightsholder grant where the source page does not clearly authorize redistribution. The current inventory at [DATASET_LICENSE_AUDIT.md](DATASET_LICENSE_AUDIT.md) remains a useful registry snapshot, not legal clearance.

## Release gates

1. Remove the unsupported `Public Domain`/`CC0`/`DbCL-1.0` values from user-facing provenance labels or mark them explicitly unverified until evidence is recorded.
2. Keep all bundled assets blocked from public redistribution until exact source/version match and applicable rights are established. Highest-priority blockers are Titanic competition data, California Housing/StatLib, heart disease, mall customers, insurance, and Pima data authority.
3. For UCI-origin candidates, match source bytes/version and add CC BY 4.0 attribution and transformation notices before claiming clearance.
4. Store evidence in the dataset manifest, and make the catalog show unknown/restricted status honestly. Do not silently replace or delete current data as part of the licensing audit.

## Primary references

- [Kaggle dataset documentation — publisher-selected license field](https://www.kaggle.com/docs/datasets)
- [scikit-learn toy dataset sources](https://scikit-learn.org/stable/datasets/toy_dataset.html)
- [scikit-learn real-world dataset sources](https://scikit-learn.org/stable/datasets/real_world.html)
- [UCI Machine Learning Repository](https://archive.ics.uci.edu/)
- [Kaggle Titanic competition data/rules](https://www.kaggle.com/competitions/titanic/data)
- [Palmer Penguins data project](https://allisonhorst.github.io/palmerpenguins/)

The same UCI page language and CC BY 4.0 terms cited above apply to the UCI entries that list that license. CC BY 4.0 does not resolve whether a third-party uploader had authority to license upstream material; the matching origin and licensed scope must still be established.

## Publisher-file verification progress (2026-12-19)

Two publisher archives were downloaded from UCI and hashed (SHA-256) so
future bundling can match against a known-good source instead of a
placeholder. This verifies the **source files**, not the bundled
runtime sketches (which are generated locally and are not these files);
redistribution of either dataset still requires adopting the publisher
files, recording the equivalence/mapping, and adding the attribution
credit at the point of distribution.

| Registry IDs | Publisher archive | Bytes | SHA-256 | Contents | License |
| --- | --- | --- | --- | --- | --- |
| `wine`, `wine-full` | `wine.zip` (UCI Wine, DOI `10.24432/C5PC7J`) | 6038 | `2bae62c4481220623579d4c4fb36b55652b6b75e06e49fa1981b8198362dfdab` | `Index`, `wine.data`, `wine.names` | CC BY 4.0 (Aeberhard & Forina) |
| `breast-cancer`, `breast-cancer-full` | `breast+cancer+wisconsin+diagnostic.zip` (UCI WDBC, DOI `10.24432/C5DW2B`) | 51284 | `bc154869ef13f753f9e2b5a17e248cfe1ba4b6721db7c4da9f4880e40b05d3af` | `wdbc.data`, `wdbc.names` | CC BY 4.0 (Wolberg et al.) |

Status after this step: source identity and license verified for these
two; bundled redistribution remains **blocked** until the publisher
files are adopted as the bundled source and the CC BY attribution
strings ship with them. All other entries retain their prior blocked
status above.
