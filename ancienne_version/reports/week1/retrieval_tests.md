# Tableau des cinq tests

Modèle `BAAI/bge-small-en-v1.5`, index FAISS `IndexFlatIP` (14411 passages), similarité cosinus, top-3.

| Test ID | Question | Passages attendus | Top-3 retrouvés (score) | Sources | Observations |
|---|---|---|---|---|---|
| T1 | What is vitiligo? | `intechopen_24971::sec0000`<br>`intechopen_69700::sec0001`<br>`edf_vitiligo_guideline_2011::sec0009`<br>`intechopen_69401::sec0006`<br>`intechopen_24972::sec0000`<br>Vitiligo is an acquired (often common, chronic, progressive) depigmenting disorder of the skin and mucous membranes caused by the selective destruction/loss of melanocytes, producing milky-white macules and patches; prevalence about 0.5-2% of the population. | #1 `intechopen_83589::sec0002` (0.831)<br>#2 `intechopen_83589::sec0001` (0.830)<br>#3 `intechopen_69700::sec0001` (0.814) | #1 Vitiligo: Pathogenesis, Clinical Features, and Treatment — IntechOpen, section: 1. Introduction · anchor: #p5<br>#2 Vitiligo: Pathogenesis, Clinical Features, and Treatment — IntechOpen, section: 1. Introduction · anchor: #p2<br>#3 Histopathology and Molecular Pathology of Vitiligo — IntechOpen, section: 1. Introduction · anchor: #p2 | Succès : 2/3 pertinents ; rang 2 et 3 = définitions (dépigmentation, destruction des mélanocytes), dont un passage attendu ; le rang 1 (impact psychosocial) commence par « Vitiligo is… » mais ne définit pas la maladie (similarité de forme). 4 passages attendus sur 5 dans le top-10. |
| T2 | What are the clinical features of bullous pemphigoid? | `bad_dermatology_handbook_2020::sec0066`<br>`intechopen_59076::sec0013`<br>`intechopen_59076::sec0014`<br>`edf_pemphigoid_guideline_2012::sec0000`<br>`edf_pemphigoid_guideline_2012::sec0006`<br>Elderly patients; intense pruritus; tense, serous (sometimes haemorrhagic) blisters on normal or erythematous/urticarial skin, flexural distribution (limbs, abdomen, groin, axillae); Nikolsky sign negative; a non-bullous prodromal phase with eczematous or urticarial lesions; bullae absent in up to 20%. | #1 `intechopen_59076::sec0016` (0.816)<br>#2 `intechopen_59076::sec0001` (0.809)<br>#3 `intechopen_59076::sec0000` (0.799) | #1 Bullous Pemphigoid — IntechOpen, section: 7. Clinical features · anchor: #p26<br>#2 Bullous Pemphigoid — IntechOpen, section: 1. Introduction · anchor: #p2<br>#3 Bullous Pemphigoid — IntechOpen, section: Abstract | Succès : 3/3 pertinents, tous issus du chapitre « Bullous Pemphigoid » (bulles tendues, prurit, lésions urticariennes, variantes cliniques). Redondance : un seul document dans le top-3 ; la fiche BAD et la guideline EDF attendues ne remontent pas. |
| T3 | What is the role of the IL-23/Th17 axis in the pathogenesis of psoriasis? | `intechopen_80574::sec0007`<br>`intechopen_80574::sec0008`<br>`intechopen_80574::sec0012`<br>`intechopen_80572::sec0011`<br>`intechopen_54988::sec0017`<br>`intechopen_54988::sec0021`<br>`intechopen_1226002::sec0004`<br>`intechopen_66296::sec0006`<br>Dendritic cells produce IL-23 (and IL-12), which promotes the survival/expansion of Th17 cells; Th17 cells secrete IL-17A/F and IL-22 acting on keratinocytes, which proliferate abnormally and produce antimicrobial peptides and chemokines that amplify inflammation (feedback loop); basis of anti-IL-17/IL-23 biologics. | #1 `intechopen_80574::sec0011` (0.920)<br>#2 `intechopen_32474::sec0023` (0.913)<br>#3 `intechopen_44175::sec0034` (0.909) | #1 Developing Novel Molecular Targeted Therapeutics for Topical Treatment of Psoriasis — IntechOpen, section: 2. IL-23/IL-17 axis is a major immune pathway in the development of psoriasis > 2.3 IL-17 is a central proinflammatory effector cytokine in psoriasis · anchor: #p11<br>#2 Insights into the Pathogenesis and Treatment of Psoriasis — IntechOpen, p. 7 · section: 5. The IL-12/23 and its role in the immunopathogenesis psoriasis<br>#3 Psoriasis as a Chess Board — An Update of Psoriasis Pathophysiology — IntechOpen, section: 5. The IL–12/23 and its role in the immunopathogenesis psoriasis · anchor: #P41 | Succès : 3/3 pertinents (IL-23 → Th17 → IL-17) ; 3 passages attendus dans le top-10. Les rangs 2 et 3 sont quasi identiques (deux chapitres des mêmes auteurs détectés comme quasi-doublons) : redondance. |
| T4 | What are the recommended treatments for classical scabies according to European guidelines? | `edf_scabies_iusti_guideline_2017::sec0009`<br>`edf_scabies_iusti_guideline_2017::sec0000`<br>`edf_scabies_iusti_guideline_2017::sec0010`<br>IUSTI/EDF 2017: recommended = permethrin 5% cream head to toe, washed off after 8-12 h and repeated after 7-14 days (Ib, A); oral ivermectin 200 µg/kg, two doses one week apart (Ib, A); benzyl benzoate 10-25% lotion; alternatives = malathion, ivermectin 1% lotion, sulfur, synergized pyrethrins. | #1 `edf_scabies_iusti_guideline_2017::sec0007` (0.857)<br>#2 `edf_scabies_iusti_guideline_2017::sec0001` (0.786)<br>#3 `edf_scabies_iusti_guideline_2017::sec0000` (0.783) | #1 European guideline: Scabies — European Dermatology Forum, p. 4 · section: Developed by the IUSTI-Europe Guideline Editorial Board > General principles of treatment (figure 1)<br>#2 European guideline: Scabies — European Dermatology Forum, p. 3 · section: Developed by the IUSTI-Europe Guideline Editorial Board > Guideline development<br>#3 European guideline: Scabies — European Dermatology Forum, p. 2 · section: Developed by the IUSTI-Europe Guideline Editorial Board > Abstract | Succès partiel : 2/3 pertinents (principes généraux de traitement ; résumé listant perméthrine 5 %, ivermectine orale, benzoate de benzyle) ; le passage le plus précis « Recommended treatments » n'est pas dans le top-3 mais figure dans le top-10. Le rang 2 (méthode de mise à jour de la guideline) est hors sujet. |
| T5 | Which creams or gels are used for a teenager with blackheads and red inflamed spots on the face? | `bad_dermatology_handbook_2020::sec0061`<br>`intechopen_53303::sec0041`<br>`intechopen_53303::sec0042`<br>`intechopen_53303::sec0046`<br>`intechopen_53501::sec0006`<br>`edf_acne_guideline_2025::sec0053`<br>The question paraphrases mild-to-moderate (comedonal / papulopustular) acne vulgaris without using the word acne: topical retinoids (adapalene, tretinoin), benzoyl peroxide, topical antibiotics (clindamycin) preferably combined with BPO, azelaic acid; fixed combinations adapalene + BPO. | #1 `intechopen_53501::sec0000` (0.669)<br>#2 `intechopen_28313::sec0015` (0.667)<br>#3 `intechopen_53378::sec0021` (0.666) | #1 The Use of Topical Retinoids in Acne — IntechOpen, section: Abstract<br>#2 Topical Therapies for Psoriasis — IntechOpen, p. 6 · section: 3. Topical antipsoriatic medications > 3.1.2 Mometasone<br>#3 Pediatric Acne — IntechOpen, section: 2. Classification of pediatric acne > 2.3. Mid-childhood acne > 2.3.2. Treatment · anchor: #tab4 | Succès partiel : 2/3 pertinents (rétinoïdes topiques en 1re intention ; traitements topiques de l'acné prépubère) sans que la question contienne « acne » : correspondance sémantique blackheads/red spots → comédons/acné. Rang 2 hors sujet (crème de mométasone pour le psoriasis : attirée par « cream », « inflamed »). Aucun passage attendu dans le top-10. |

## Texte des passages retrouvés

### T1 — What is vitiligo?

**#1 — score 0.8307** — `intechopen_83589::sec0002` — *Vitiligo: Pathogenesis, Clinical Features, and Treatment* (IntechOpen)  
Localisation : section: 1. Introduction | anchor: #p5  
URL : https://www.intechopen.com/chapters/83589

> Vitiligo is a psychologically devastating skin disease, and it is associated with depression, stress, fear, shame, insecurity, sadness, and low self-esteem, which could lead to social isolation or even suicidal ideation. Therefore, vitiligo has considerable psychological and social effects on daily life.

**#2 — score 0.8304** — `intechopen_83589::sec0001` — *Vitiligo: Pathogenesis, Clinical Features, and Treatment* (IntechOpen)  
Localisation : section: 1. Introduction | anchor: #p2  
URL : https://www.intechopen.com/chapters/83589

> Vitiligo is a pigmentation disorder characterized by depigmented macules and patches on the skin. The prevalence of vitiligo ranges from 0.4 to 2.0% worldwide. Vitiligo has no predilection for age, gender, racial background, or skin types. The peak period of onset is between 10–30 years, although it can develop at any age. Vitiligo is classified as an autoimmune disease having a genetic basis and an association with environmental factors, including chemical triggers, skin injury, sunburn, and virus infection. Vitiligo is considered to develop as a result of metabolic, oxidative stress, and cell detachment abnormalities. Vitiligo is classified into two major forms: nonsegmental vitiligo (NSV)…

**#3 — score 0.8138** — `intechopen_69700::sec0001` — *Histopathology and Molecular Pathology of Vitiligo* (IntechOpen)  
Localisation : section: 1. Introduction | anchor: #p2  
URL : https://www.intechopen.com/chapters/69700

> Vitiligo is a common acquired, idiopathic, progressive disorder which is characterized by the development of depigmented milky white macules of variable sizes. These often enlarge and coalesce to form extensive areas of leukoderma. It equally affects both sexes with a worldwide prevalence of 0.1–2%. It is a psychologically devastating and frequently resistant to treatment. The basic defect in vitiligo is a selective destruction of functional melanocytes. The role of histopathology in the diagnosis of vitiligo is not yet fully established. So much so that routinely in these cases biopsy is not performed. The diagnosis is made primarily on clinical grounds.

### T2 — What are the clinical features of bullous pemphigoid?

**#1 — score 0.8161** — `intechopen_59076::sec0016` — *Bullous Pemphigoid* (IntechOpen)  
Localisation : section: 7. Clinical features | anchor: #p26  
URL : https://www.intechopen.com/chapters/59076

> Pemphigoid nodularis is a rare clinical type of BP commonly seen in elderly women. It may present with prurigo-nodularis-like intensely itchy nodules, papules and BP-like blisters together. In childhood BP, there are some clinical differences. Commonly, the disease first appears acrally in infants and then may generalize. The face, palms and soles are frequently affected. Genital involvement is seen in older children. In most children, the disease lasts less than 1 year. PG is a special clinical variant of BP seen especially during late pregnancy, but it may occur at any time of pregnancy or immediately after delivery. In general, it starts from the abdomen, especially from periumbilical reg…

**#2 — score 0.8093** — `intechopen_59076::sec0001` — *Bullous Pemphigoid* (IntechOpen)  
Localisation : section: 1. Introduction | anchor: #p2  
URL : https://www.intechopen.com/chapters/59076

> Bullous pemphigoid (BP) is a chronic, acquired, autoimmune bullous disease characterized by subepidermal bullae. It is the most common bullous disease, and its incidence has been gradually increasing. It is usually seen in the elderly, but rarely may also be seen in children. In general, the clinical manifestations are tense bullae, urticarial lesions and intense pruritus. Although mucosal findings are not common, oral findings are observed in 10–25% of cases. Autoantibodies against hemidesmosomal proteins BP230 (BPAG1) and BP180 (BPAG2 or type XVII collagen) are blamed for the pathogenesis.

**#3 — score 0.7986** — `intechopen_59076::sec0000` — *Bullous Pemphigoid* (IntechOpen)  
Localisation : section: Abstract  
URL : https://www.intechopen.com/chapters/59076

> Bullous pemphigoid (BP) is a chronic, acquired, autoimmune bullous disease characterized by subepidermal bullae. It is usually seen in the elderly but, rarely, may also be seen in children. Autoantibodies against hemidesmosomal proteins BP230 (BPAG1) and BP180 (BPAG2 or type XVII collagen) are blamed for the pathogenesis. Clinically, it is characterized by large, tense blisters. Blisters can occur on normal skin or erythematous base with a predilection of flexural aspects of the limbs, abdomen, groin and axillae. Mucous membrane involvement is seen in about 10–35% of the patients. For treatment, general maintenance of BP patients is the first step. Systemic steroids are the common treatment …

### T3 — What is the role of the IL-23/Th17 axis in the pathogenesis of psoriasis?

**#1 — score 0.9203** — `intechopen_80574::sec0011` — *Developing Novel Molecular Targeted Therapeutics for Topical Treatment of Psoriasis* (IntechOpen)  
Localisation : section: 2. IL-23/IL-17 axis is a major immune pathway in the development of psoriasis > 2.3 IL-17 is a central proinflammatory effector cytokine in psoriasis | anchor: #p11  
URL : https://www.intechopen.com/chapters/80574

> IL-23 is required for autoimmune inflammation mediated by TH17 cells and produces large amounts of IL-17 in vivo. IL-23 injection into skin of wild-type mice induces psoriasis-like symptoms, but not in IL-17 knockout mice, and if the wild-type mice are pre-treated with IL-17 antibody, IL-23-induced disease is blocked, suggesting that IL-17 is downstream of IL-23 and critical role in psoriasis pathogenesis.

**#2 — score 0.9134** — `intechopen_32474::sec0023` — *Insights into the Pathogenesis and Treatment of Psoriasis* (IntechOpen)  
Localisation : p. 7 | section: 5. The IL-12/23 and its role in the immunopathogenesis psoriasis  
URL : https://www.intechopen.com/chapters/32474

> IL-23 could also mediate and sustain late-stage chronic inflammation by the production of IL-17 by Th17 (Aggarwal et al., 2003). IL-23 plays an important role as a central growth factor (Korn et al., 2009; Miossec et al., 2009; Romagnani et al., 2009). In presence of TGF-┚ and IL-6, IL-23 helps in development of Th17 cells whereas TGF-┚ is inhibitory to production of IL-22 (Ghoreschi et al., 2010; Volpe et al., 2008; Zheng et al., 2007) (Figure 2).

**#3 — score 0.9095** — `intechopen_44175::sec0034` — *Psoriasis as a Chess Board — An Update of Psoriasis Pathophysiology* (IntechOpen)  
Localisation : section: 5. The IL–12/23 and its role in the immunopathogenesis psoriasis | anchor: #P41  
URL : https://www.intechopen.com/chapters/44175

> Moreover, they found comparable efficacy of anti human IL-23 mAb with anti TNF-α (infliximab) in blocking the development of psoriasis. They also showed a significant decrease in CD3+ T cells mainly in the epidermis of mice treated with anti human IL-23 mAb in comparison to control mice. IL-23 could also mediate and sustain late-stage chronic inflammation by the production of IL-17 by Th17. IL-23 plays an important role as a central growth factor. In presence of TGF-β and IL-6, IL-23 helps in development of Th17 cells whereas TGF-β is inhibitory to production of IL-22 ( Figure 2). Figure 2. The pivotal role of some of IL-12 and IL-23 in psoriasis etiopathogenesis: How blocking the effects of…

### T4 — What are the recommended treatments for classical scabies according to European guidelines?

**#1 — score 0.8565** — `edf_scabies_iusti_guideline_2017::sec0007` — *European guideline: Scabies* (European Dermatology Forum)  
Localisation : p. 4 | section: Developed by the IUSTI-Europe Guideline Editorial Board > General principles of treatment (figure 1)  
URL : https://www.guidelines.edf.one/files/guideline-22.pdf

> Ten new clinical trials on scabies treatment have been published since the previous guideline in 2010,,,,,,,,,. Recent data are focused on mass population treatment, usually with ivermectin. Based on the existing comparative studies addressing the efficacy of different anti-scabetic treatments, a distinction was made only between "recommended" and "alternative" treatments. The availability of antiscabetic drugs differ in European countries therefore, in practice, the choice of the treatment to use is also variable. Topical treatment should be applied to all skin regions including scalp, groin, navel, external genitalia, finger and toe web spaces and the skin beneath the ends of the nails at …

**#2 — score 0.7856** — `edf_scabies_iusti_guideline_2017::sec0001` — *European guideline: Scabies* (European Dermatology Forum)  
Localisation : p. 3 | section: Developed by the IUSTI-Europe Guideline Editorial Board > Guideline development  
URL : https://www.guidelines.edf.one/files/guideline-22.pdf

> This guideline has been updated by reviewing the existing guidelines including the European Guideline for the Management of Scabies (2010), the CDC guidelines (2015), and the BASHH guideline (2007). A comprehensive literature search of publications from 2010 to April 2016 was also conducted (Annex 1. Search strategy). -New treatment recommendations. -Addition of a section on mass population treatment. -Audit standards added.

**#3 — score 0.7835** — `edf_scabies_iusti_guideline_2017::sec0000` — *European guideline: Scabies* (European Dermatology Forum)  
Localisation : p. 2 | section: Developed by the IUSTI-Europe Guideline Editorial Board > Abstract  
URL : https://www.guidelines.edf.one/files/guideline-22.pdf

> Scabies is caused by Sarcoptes scabiei var. hominis. The disease can be sexually transmitted. Patients' main complaint is nocturnal itch. Disseminated, excoriated, erythematous papules are usually seen on the anterior trunk and limbs. Crusted scabies occurs in immuno-compromised hosts and may be associated with reduced or absent pruritus. Recommended treatments are permethrin 5% cream, oral ivermectin and benzyl benzoate 25% lotion. Alternative treatments are malathion 0.5% aqueous lotion, ivermectin 1% lotion and sulfur 6-33% cream, ointment or lotion. Crusted scabies therapy requires a topical scabicide and oral ivermectin. Mass treatment of large populations with endemic disease can be pe…

### T5 — Which creams or gels are used for a teenager with blackheads and red inflamed spots on the face?

**#1 — score 0.6690** — `intechopen_53501::sec0000` — *The Use of Topical Retinoids in Acne* (IntechOpen)  
Localisation : section: Abstract  
URL : https://www.intechopen.com/chapters/53501

> Acne vulgaris is the most common skin disease in adolescents and young adults and has serious influence on quality of life of the patients. Acne vulgaris is the most common skin disease in adolescents and young adults and has serious influence on quality of life of the patients. The initial lesions of acne are the microcomedones that can be observed histologically in normal-appearing skin. The first step in the treatment of acne is to understand the pathophysiology of disease and to act on the factors involved in the development of acne. Increased sebum secretion from sebaceous glands, secretion of inflammatory mediators, altered keratinization and follicular plugging, and follicular coloniz…

**#2 — score 0.6672** — `intechopen_28313::sec0015` — *Topical Therapies for Psoriasis* (IntechOpen)  
Localisation : p. 6 | section: 3. Topical antipsoriatic medications > 3.1.2 Mometasone  
URL : https://www.intechopen.com/chapters/28313

> Mometasone furoate (Elocon® cream) is a potent synthetic glucocorticoid, which is commonly used in dermatological conditions (Prakash & Benfield 1998). It is available as cream, ointment and lotion formulations for the treatment of patients with atopic dermatitis, seborrhoeic dermatitis, scalp psoriasis and psoriasis vulgaris. Although mometasone demonstrates greater anti-inflammatory activity and a longer duration of action than betamethasone, it has low potential to cause adverse systemic effects such as suppression of the hypothalamic-pituitary-adrenal (HPA) axis. Moreover, its atrophogenic potential is low and no greater than that of other glucocorticoids in its class, such as betamethas…

**#3 — score 0.6665** — `intechopen_53378::sec0021` — *Pediatric Acne* (IntechOpen)  
Localisation : section: 2. Classification of pediatric acne > 2.3. Mid-childhood acne > 2.3.2. Treatment | anchor: #tab4  
URL : https://www.intechopen.com/chapters/53378

> Table 4. Prepubertal acne. Age at onset | 7–11 years Clinical presentation | Comedones, inflammatory papules and pustules, nodules, cysts Differential diagnosis | Drug induced acne, prepubertal hidradenitis suppurativa, adenoma sebaceum, keratosis pilaris, inflamed keratin cysts, demodicosis, verruca plana Treatment | Topical retinoids, topical antibiotics, topical benzoyl peroxide Oral antibiotics (erythromycin, trimethoprim, cephalexin) Oral isotretinoin Oral contraceptives, antiandrogens, low dose corticosteroids
