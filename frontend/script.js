document.getElementById('healthForm').addEventListener('submit', async (e) => {
    e.preventDefault();

    const data = {
        age: parseInt(document.getElementById('age').value),
        bp: parseInt(document.getElementById('bp').value),
        glucose: parseInt(document.getElementById('glucose').value),
        bmi: parseFloat(document.getElementById('bmi').value),
        heart_rate: parseInt(document.getElementById('heart_rate').value)
    };

    try {
        const response = await fetch('http://127.0.0.1:5000/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        if (!response.ok) throw new Error('Network response was not ok');
        const result = await response.json();

        document.getElementById('result').innerHTML = `
            <h3>Predicted Risk Level: ${result.risk}</h3>
            <p><b>Ayurvedic Tips:</b> ${result.suggestions.Ayurveda}</p>
            <p><b>Yoga Tips:</b> ${result.suggestions.Yoga}</p>
        `;
    } catch (error) {
        document.getElementById('result').innerHTML = `
            <p style="color:red;">Error: Could not connect to backend. Make sure Flask is running.</p>
        `;
        console.error(error);
    }
});