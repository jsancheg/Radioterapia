#from IPython.testing.plugin.simplevars import x
import pandas as pd
import numpy as np
#from numpy.f2py.crackfortran import l
from numpy.linalg import inv
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.covariance import LedoitWolf
from itertools import product


def fit_predict_prophet(train, val, params):

    regressors = [c for c in train.columns if c not in ['ds','y','equipo']]

    m = Prophet(
        weekly_seasonality = True,
        **params
    )

    for r in regressors:
        m.add_regressor(r)

    m.fit(train)

    forecast = m.predict(val)

    return forecast["yhat"].values


def tune_total(train, val, regressors, param_grid):
    train_total = train.groupby("ds")["y"].sum().reset_index()
    val_total = val.groupby("ds")["y"].sum().reset_index()

    train_reg = train.groupby("ds")[regressors].mean().reset_index()
    val_reg = val.groupby("ds")[regressors].mean().reset_index()

    train_total = train_total.merge(train_reg, on = "ds")
    val_total = val_total.merge(val_reg, on = "ds")

    best_params = None
    best_rmse = np.inf

    for cps,sps in product(
        param_grid["changepoint_prior_scale"],
        param_grid["seasonality_prior_scale"]
    ):
        params = {
            "changepoint_prior_scale":cps,
            "seasonality_prior_scale":sps
        }

        pred = fit_predict_prophet(train_total, val_total, params)

        rmse = np.sqrt(mean_squared_error(val_total["y"], pred))

        if rmse < best_rmse:
            best_rmse = rmse
            best_params = params

    return best_params



def bottom_up_models(train_full, best_params, regressors, equipos):
    import pandas as pd
    from prophet import Prophet

    models={}
    residuals=[]
    results=[]

    for eq in equipos:
        df_eq = train_full[train_full["equipo"] == eq].copy()

        # Prophet expexts ds, y + regressors
        df_model = df_eq[["ds","y"] + regressors]

        print(df_model.columns)

        m = Prophet(weekly_seasonality=True, **best_params)


        for r in regressors:
            m.add_regressor(r)

        m.fit(df_model)

        pred = m.predict(df_model)

        res = df_model["y"].values - pred["yhat"].values

        # Store residuals
        residuals.append(res)

        # Store model
        models[eq] = m

        # Build output dataframe
        df_result = pd.DataFrame({
            "ds":df_model["ds"].values,
            "equipo":eq,
            "festivo":df_model["festivo"].values,
            "fin_de_semana":df_model["fin_de_semana"].values,
            "control_de_calidad":df_model["control_de_calidad"].values,
            "falla": df_model["falla"].values,
            "mantenimiento": df_model["mantenimiento"].values,
            "capacidad":df_model["capacidad"].values,
            "y": df_model["y"].values,
            "yhat": pred["yhat"].values,
            "residual":res
        })


        results.append(df_result)


    #combine all equipment
    results_df = pd.concat(results, ignore_index = True)
    results_df["yhat"] = results_df["yhat"].clip(lower = 0)
    results_df["residual"] = results_df["y"] - results_df["yhat"]

    return models, residuals, results_df


def top_down_total(train_full, best_params, regressors):
    train_full = train_full.copy()
    train_full["ds"] = pd.to_datetime(train_full["ds"])

    train_total = train_full.groupby("ds")["y"].sum().reset_index()
    train_reg = train_full.groupby("ds")[regressors].mean().reset_index()

    train_total = train_total.merge(train_reg, on = "ds")

    m_total = Prophet(weekly_seasonality=True, **best_params)

    for r in regressors:
        m_total.add_regressor(r)

    m_total.fit(train_total)

    pred_total_train = m_total.predict(train_total)

    train_total_1 = (train_full.groupby("ds", as_index = False)['y'].sum())
    df_compare = train_total_1.merge(
        pred_total_train[["ds","yhat"]],
        on = "ds",
        how = "inner"
    )

    df_compare = train_total_1.merge(pred_total_train[["ds","yhat"]] , on = "ds", how = "inner")

    df_compare["yhat"] = df_compare["yhat"].clip(lower = 0)
    df_compare["residuals"] = df_compare["y"] - df_compare["yhat"]
    res_total = train_total["y"].values - pred_total_train["yhat"].values

    return pred_total_train, df_compare, res_total, m_total


def cal_residual_matrix(res_total, residuals_ds_equipos, equipos):
    # equipos: it is a numpy array containing the names of the equipos
    labels = ["total"] + list(equipos)
    residual_matrix = np.vstack([res_total] + residuals_ds_equipos)
    residual_matrix = np.nan_to_num(residual_matrix, nan = 0.0)

    df_residuals = pd.DataFrame(residual_matrix, index = labels)
    return residual_matrix, df_residuals


def compute_covariance_matrices(residual_df):
    W = np.cov(residual_df)
    W += np.eye(W.shape[0]) * 1e-6

    lw = LedoitWolf()
    W_shrink = lw.fit(residual_df.T).covariance_
    return W, lw, W_shrink

def summing_matrix(equipos):
    n = len(equipos)
    S = np.vstack(
        [np.ones((1,n)),
            np.eye(n)])
    return S


def fc_bottom_up_test(test_dates, test, m_total, models, equipos, regressors):
    #h = len(test_dates)
    bottom = []
    results = []

    for eq in equipos:
        future = test[test["equipo"] == eq][["ds"] + regressors]
        pred = models[eq].predict(future)
        bottom.append(pred["yhat"].values)

        res = test[test["equipo"] == eq]["y"].values - pred["yhat"].values

        df_result = pd.DataFrame({
        "ds":future["ds"].values,
        "equipo":eq,
        "festivo":future["festivo"].values,
        "fin_de_semana":future["fin_de_semana"].values,
        "control_de_calidad":future["control_de_calidad"].values,
        "falla": future["falla"].values,
        "mantenimiento": future["mantenimiento"].values,
        "capacidad":future["capacidad"].values,
        "y": test[test["equipo"] == eq]["y"].values,
        "yhat": pred["yhat"].values,
        "residual":res
         })


        results.append(df_result)


    #combine all equipment
    results_df = pd.concat(results, ignore_index = True)

    bottom = np.array(bottom)

    # total forecast
    future_total = test.groupby("ds")[regressors].mean().reset_index()
    total_pred = m_total.predict(future_total)["yhat"].values

    # Stack
    yhat_matrix = np.vstack([total_pred, bottom])

    return  results_df, yhat_matrix, total_pred


def mint_reconcile(Yhat, W, S):

    P = S @ inv(S.T @ inv(W) @ S) @ (S.T @ inv(W))
    Ytilde = np.zeros_like(Yhat)

    for t in range(Yhat.shape[1]):
        Ytilde[:, t] = P @ Yhat[:, t]

    return Ytilde
    import io
    import os
    import tempfile
    from fastapi import FastAPI, File, UploadFile, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse
    from pypdf import PdfReader
    from pdf2docx import Converter

    app = FastAPI(title="PDF to DOCX Converter")

    def is_scanned_pdf(file_bytes: bytes, min_chars_per_page: int = 40) -> bool:
        """
        Checks whether a PDF is primarily scanned images or lacks selectable text.
        """
        reader = PdfReader(io.BytesIO(file_bytes))
        if len(reader.pages) == 0:
            return True

        total_chars = sum(len((page.extract_text() or "").strip()) for page in reader.pages)
        avg_chars = total_chars / len(reader.pages)

        # If the document has almost no extractable text, it is considered scanned
        return avg_chars < min_chars_per_page


    @app.get("/", response_class=HTMLResponse)
    async def serve_index():
        return """
        <!DOCTYPE html>
        <html lang="en">
        <head>
          <meta charset="UTF-8" />
          <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
          <title>PDF to DOCX Converter</title>
          <script src="https://cdn.tailwindcss.com"></script>
        </head>
        <body class="bg-slate-50 min-h-screen flex items-center justify-center p-4">
          <div class="max-w-md w-full bg-white rounded-2xl shadow-lg border border-slate-200 p-8">
            <h1 class="text-2xl font-bold text-slate-800 text-center">PDF to DOCX Converter</h1>
            <p class="text-sm text-slate-500 text-center mt-2 mb-6">
              Convert PDFs with selectable text into editable Word documents.
            </p>

            <div id="drop-zone" class="border-2 border-dashed border-slate-300 rounded-xl p-6 text-center cursor-pointer hover:border-indigo-500 transition-colors">
              <input type="file" id="pdf-input" accept=".pdf" class="hidden" />
              <svg class="mx-auto h-12 w-12 text-slate-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
              </svg>
              <p class="mt-2 text-sm font-medium text-slate-700" id="file-label">Click or drag & drop a PDF file here</p>
              <p class="text-xs text-slate-400 mt-1">Only text-selectable PDFs supported</p>
            </div>

            <div id="status-box" class="hidden mt-4 p-4 rounded-lg text-sm"></div>

            <button id="convert-btn" disabled class="w-full mt-6 py-3 px-4 rounded-xl font-semibold text-white bg-indigo-600 disabled:opacity-50 disabled:cursor-not-allowed hover:bg-indigo-700 transition">
              Convert Document
            </button>

            <div id="download-container" class="hidden mt-4">
              <a id="download-link" href="#" class="w-full block text-center py-3 px-4 rounded-xl font-semibold text-indigo-700 bg-indigo-50 hover:bg-indigo-100 border border-indigo-200 transition">
                Download .docx
              </a>
            </div>
          </div>

          <script>
            const input = document.getElementById('pdf-input');
            const dropZone = document.getElementById('drop-zone');
            const fileLabel = document.getElementById('file-label');
            const convertBtn = document.getElementById('convert-btn');
            const statusBox = document.getElementById('status-box');
            const downloadContainer = document.getElementById('download-container');
            const downloadLink = document.getElementById('download-link');

            let selectedFile = null;

            dropZone.onclick = () => input.click();
            input.onchange = (e) => handleFile(e.target.files[0]);

            dropZone.ondragover = (e) => { e.preventDefault(); dropZone.classList.add('border-indigo-500'); };
            dropZone.ondragleave = () => dropZone.classList.remove('border-indigo-500');
            dropZone.ondrop = (e) => {
              e.preventDefault();
              dropZone.classList.remove('border-indigo-500');
              if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
            };

            function handleFile(file) {
              if (!file || !file.name.endsWith('.pdf')) {
                showStatus('Please upload a valid .pdf file.', 'error');
                return;
              }
              selectedFile = file;
              fileLabel.textContent = file.name;
              convertBtn.disabled = false;
              statusBox.classList.add('hidden');
              downloadContainer.classList.add('hidden');
            }

            function showStatus(message, type) {
              statusBox.textContent = message;
              statusBox.className = 'mt-4 p-4 rounded-lg text-sm ' +
                (type === 'error' ? 'bg-red-50 text-red-700 border border-red-200' :
                 type === 'warning' ? 'bg-amber-50 text-amber-800 border border-amber-200' :
                 type === 'info' ? 'bg-blue-50 text-blue-700 border border-blue-200' :
                 'bg-emerald-50 text-emerald-700 border border-emerald-200');
              statusBox.classList.remove('hidden');
            }

            convertBtn.onclick = async () => {
              if (!selectedFile) return;

              convertBtn.disabled = true;
              convertBtn.textContent = 'Analyzing and converting...';
              statusBox.classList.add('hidden');
              downloadContainer.classList.add('hidden');

              const formData = new FormData();
              formData.append('file', selectedFile);

              try {
                const response = await fetch('/convert', {
                  method: 'POST',
                  body: formData
                });

                if (!response.ok) {
                  const errData = await response.json();
                  showStatus(errData.detail || 'An error occurred during conversion.', 'warning');
                  convertBtn.disabled = false;
                  convertBtn.textContent = 'Convert Document';
                  return;
                }

                const blob = await response.blob();
                const downloadUrl = window.URL.createObjectURL(blob);
                const filename = selectedFile.name.replace(/\\.pdf$/i, '.docx');

                downloadLink.href = downloadUrl;
                downloadLink.download = filename;
                downloadContainer.classList.remove('hidden');
                showStatus('Conversion successful!', 'success');
              } catch (err) {
                showStatus('Connection failed. Please try again.', 'error');
              } finally {
                convertBtn.disabled = false;
                convertBtn.textContent = 'Convert Document';
              }
            };
          </script>
        </body>
        </html>
        """


    @app.post("/convert")
    async def convert_pdf(file: UploadFile = File(...)):
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        file_bytes = await file.read()

        # Step 1: Detect scanned document / lack of selectable text
        try:
            if is_scanned_pdf(file_bytes):
                raise HTTPException(
                    status_code=422,
                    detail="This appears to be a scanned document or image-only PDF. This tool is focused on PDFs with selectable text."
                )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not read PDF structure: {str(e)}")

        # Step 2: Convert to DOCX
        temp_pdf_path = None
        temp_docx_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
                temp_pdf.write(file_bytes)
                temp_pdf_path = temp_pdf.name

            temp_docx_path = temp_pdf_path.replace(".pdf", ".docx")

            cv = Converter(temp_pdf_path)
            cv.convert(temp_docx_path)
            cv.close()

            output_filename = os.path.splitext(file.filename)[0] + ".docx"
            return FileResponse(
                path=temp_docx_path,
                filename=output_filename,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Conversion error: {str(e)}")
        finally:
            # Cleanup temporary input PDF file
            if temp_pdf_path and os.path.exists(temp_pdf_path):
                os.remove(temp_pdf_path)
