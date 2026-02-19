document.getElementById("symptom-form").addEventListener("submit", async function (e) {
  e.preventDefault();

  const symptoms = document.getElementById("symptoms").value;
  const resultDiv = document.getElementById("result");

  resultDiv.innerHTML = "Checking symptoms...";

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symptoms })
    });

    const data = await res.json();

    if (data.error) {
      resultDiv.innerHTML = `<p style="color:red;">${data.error}</p>`;
      return;
    }

    resultDiv.innerHTML = `
      <h3>Predicted Condition: ${data.disease}</h3>
      <p><b>Medicines:</b> ${data.medicines.length ? data.medicines.join(", ") : "Not available"}</p>
      <p><b>Home Remedies:</b> ${data.home_remedies.length ? data.home_remedies.join(", ") : "Not available"}</p>
      <p style="font-size:12px;color:gray;">${data.disclaimer}</p>
    `;
  } catch (err) {
    resultDiv.innerHTML = "<p style='color:red;'>Something went wrong.</p>";
    console.error(err);
  }
});