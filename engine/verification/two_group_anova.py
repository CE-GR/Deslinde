"""Contrasta una identidad ANOVA en datos individuales y una tabla escaneada."""
import csv
from decimal import Decimal
import io
from pathlib import Path

from engine.paths import OCR
import re
import subprocess
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

from engine.verification.tabular_statistics import clean, data_citation, source_page
from engine.verification.measurements import Component, OPEN, YES
from engine.verification.group_projection import definition, equations, rounded_result

ANALOGY=re.compile(r"If to each plant were assigned a value of a variate y, the same for all members of each species, "
                   r"the analysis of variance of y, between the portions accountable by linear regression on the "
                   r"measurements [\w%.,\s-]{2,28}, and the residual variation after fitting such a regression, would be "
                   r"identical with (Table [IVX]+), if y were given appropriate equal and opposite values for the two species\.")
PROPORTION=re.compile(r"The proportion \(([\d.·-]+) per cent\.\) of the sum of squares within species could "
                      r"therefore have been found simply as [I1]/\(1 \+ (\d+)D\)\.")


def parse_ss_cells(printed, digits):
    """Lost decimal in a cropped cell is allowed only if the printed table fixes its scale."""
    if len(printed)!=3 or len(digits)!=3:
        return None
    parsed=[]
    for raw, crop in zip(printed,digits):
        if not re.fullmatch(r"[0-9.·-]+",crop):
            return None
        stream=re.sub(r"[.·-]","",crop)
        if re.fullmatch(r"\d+[.·-]\d+",raw) and stream==re.sub(r"[.·-]","",raw):
            parsed.append(Decimal(re.sub(r"[·-]",".",raw)))
        else:
            parsed.append(None)
    between,within,total=parsed
    if between is None or total is None or between<=0 or total<=between:
        return None
    if within is None:
        stream=re.sub(r"[.·-]","",digits[1])
        precision=-total.as_tuple().exponent
        if between.as_tuple().exponent!=total.as_tuple().exponent or len(stream)<=precision or precision<=0:
            return None
        within=Decimal(stream).scaleb(-precision)
    if between+within!=total or within<=0:
        return None
    return between,within,total


def read_anova_table(bundle, page, label):
    if not page.ocr_used or not re.search(re.escape(label)+r"\. Analysis of variance of the crude compound",page.text,re.I):
        return None
    args=["tesseract"]
    langs=subprocess.run(["tesseract","--list-langs"],capture_output=True,text=True,timeout=5).stdout.splitlines()
    if "eng" not in langs:
        local=OCR
        if not (local/"eng.traineddata").is_file():
            return None
        args+=["--tessdata-dir",str(local)]
    with tempfile.TemporaryDirectory() as tmp:
        img=Path(tmp)/"page"
        subprocess.run(["pdftoppm","-f",str(page.page),"-l",str(page.page),"-scale-to","3300","-gray",
                        "-singlefile","-png",str(bundle.folder/bundle.main_pdf.rel_path),str(img)],check=True,capture_output=True,timeout=45)
        def ocr(path,mode,options):
            return subprocess.run([*args,str(path),"stdout","-l","eng","--psm",str(mode),"-c",options],
                                  capture_output=True,text=True,timeout=45,check=True).stdout
        raw=ocr(img.with_suffix(".png"),4,"tessedit_create_tsv=1")
        lines={}
        for cell in csv.DictReader(io.StringIO(raw),delimiter="\t",quoting=csv.QUOTE_NONE):
            if cell["level"]=="5" and cell["text"].strip():
                key=(cell["block_num"],cell["par_num"],cell["line_num"])
                lines.setdefault(key,[]).append(cell)
        rows=list(lines.values())
        texts=[" ".join(w["text"] for w in line) for line in rows]
        heads=[i for i,s in enumerate(texts) if re.search(re.escape(label)+r"\. Analysis of variance of the crude compound",s,re.I)]
        if len(heads)!=1:
            return None
        data=[]
        for words in rows[heads[0]+1:heads[0]+15]:
            tokens=[w["text"].strip() for w in words]
            for tag,offset in ((["Between","species"],2),(["Within","species"],2),(["Total"],1)):
                if tokens[:offset]==tag and len(tokens)>offset+1 and tokens[offset].isdigit():
                    data.append((tag[0],int(tokens[offset]),words[offset+1]))
        if [d[0] for d in data]!=["Between","Within","Total"]:
            return None
        digits=[]
        with Image.open(img.with_suffix(".png")) as scan:
            for _,_,w in data:
                x,y,width,height=[int(w[k]) for k in ("left","top","width","height")]
                roi=scan.crop((x-5,y-6,x+width+5,y+height+6)).resize((3*(width+10),3*(height+12)))
                path=Path(tmp)/"cell.png"
                roi.save(path)
                digits.append(ocr(path,8,"tessedit_char_whitelist=0123456789.-").strip())
        values=parse_ss_cells([v["text"] for _,_,v in data],digits)
        if values:
            return [df for _,df,_ in data],values
    return None


def fit_species_response(groups):
    if len(groups)!=2 or len(groups[0])!=len(groups[1]) or len(groups[0])<2:
        return None
    x=np.vstack(groups)
    if not np.isfinite(x).all():
        return None
    x=np.column_stack((np.ones(len(x)),x))
    if np.linalg.matrix_rank(x)!=x.shape[1] or len(x)<=x.shape[1]:
        return None
    y=np.repeat([-1.,1.],len(groups[0]))
    scores=x@np.linalg.lstsq(x,y,rcond=None)[0]
    return (float(np.dot(scores,scores)),float(np.sum((y-scores)**2)),len(y)),[x.shape[1]-1,len(y)-x.shape[1],len(y)-1]


def anova_components(text, page, bundle, src, prior_equations):
    def pending(msg):
        return [Component("Descomposición por regresión",OPEN,msg,[src])]
    analogy=ANALOGY.fullmatch(text)
    prop=PROPORTION.fullmatch(text)
    if len(prior_equations)!=1:
        return pending("Falta identificar la comparación original entre dos grupos.")
    _,statement=prior_equations[0]
    groups, source_label,_=equations(statement)
    scope=definition(bundle,groups,source_label)
    if not scope:
        return pending("Falta documentar tamaño y variables de ambos grupos.")
    n,cohort_page,fields,_,schema_page=scope
    names=[name for name,_ in fields]
    def norm(v):
        return str(v).casefold().replace("_"," ").replace("width","breadth").strip()
    tables=[t for t in bundle.tables if t.rel_path.startswith("data/") and t.source_kind in {"csv","xlsx"}
            and {norm(c) for c in t.df}>=set(map(norm,names))|{"species"}]
    if len(tables)!=1 or tables[0].truncated:
        return pending("Falta un registro completo por individuo.")
    table=tables[0]
    df=table.df.rename(columns=norm)
    if df.columns.duplicated().any() or df.species.isna().any():
        return pending("Hay especies sin identificar o columnas ambiguas.")
    labs=df.species.str.casefold().str.replace(r"^iris[- ]","",regex=True)
    samples=[df.loc[labs.eq(g),[norm(v) for v in names]].apply(pd.to_numeric,errors="coerce").to_numpy(dtype=float) for g in groups]
    if any(len(x)!=n or not np.isfinite(x).all() for x in samples):
        return pending("Faltan individuos con las cuatro mediciones de la cohorte.")
    if any(rounded_result(Decimal(str(x[:,i].mean())),ms[g])!=YES
           for g,x in enumerate(samples) for i,(_,ms) in enumerate(fields)):
        return pending("Las medias de las variables no concuerdan con la tabla original.")
    fit=fit_species_response(samples)
    if fit is None:
        return pending("La matriz de regresión no identifica todos los parámetros.")
    (explained,residual,total),dfit=fit
    cites=[src,source_page(bundle,cohort_page),source_page(bundle,schema_page),data_citation(bundle,table)]
    if prop:
        d=samples[1].mean(0)-samples[0].mean(0)
        within=sum((x-x.mean(0)).T@(x-x.mean(0)) for x in samples)
        if np.linalg.matrix_rank(within)!=len(names):
            return pending("La dispersión intragrupo no identifica la distancia.")
        D=float(d@np.linalg.solve(within,d))
        fraction=1/(1+int(prop[2])*D)
        if int(prop[2])!=n/2 or not np.isclose(fraction,residual/total,rtol=1e-12,atol=0):
            return pending("La fórmula del artículo no reproduce la descomposición de regresión.")
        printed=Decimal(re.sub(r"[·-]",".",prop[1]))
        return [Component("Fracción residual",YES,f"D={D:.10f}. La regresión y la fórmula dan {100*fraction:.8f}%.",cites),
                Component("Porcentaje en el escaneo",OPEN,f"El texto indica {printed}%. El valor sin redondear es "
                          f"{100*fraction:.8f}%. Falta confirmar la convención de presentación.",cites)]
    previous=bundle.main_pdf.pages[page.page-2] if page.page>=2 else None
    if previous is None:
        return pending("Falta la tabla ANOVA mencionada en el pasaje.")
    try:
        report=read_anova_table(bundle,previous,analogy[1])
    except (OSError,subprocess.SubprocessError,ValueError):
        report=None
    if report is None:
        return pending("La lectura independiente de grados de libertad y de las tres sumas de cuadrados no es unívoca.")
    dtable,ss=report
    cites.append(bundle.registry.register_citation(bundle.main_pdf.rel_path,f"p.{previous.page} {analogy[1]}"))
    magnitude=(float(ss[2])/total)**.5
    observed=[explained*magnitude**2,residual*magnitude**2,total*magnitude**2]
    ok=dfit==dtable and all(rounded_result(Decimal(str(a)),b)==YES for a,b in zip(observed,ss))
    return [Component("ANOVA de la respuesta igual y opuesta",YES if ok else OPEN,
                      f"OLS con intercepto sobre {total} registros. Valores por grupo ±{magnitude:.9f}, "
                      f"escala fijada únicamente por la suma total publicada {ss[2]}. "
                      f"Sumas explicada y residual reproducidas {observed[0]:.8f}, {observed[1]:.8f}; "
                      f"publicadas {ss[0]}, {ss[1]}. Grados de libertad {dfit} frente a {dtable}.",cites)]
