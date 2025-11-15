document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('churn-form');
    const predictionResultDiv = document.getElementById('prediction-result');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const formData = new FormData(form);
        const data = Object.fromEntries(formData.entries());

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: new URLSearchParams(data) 
            });

            if (response.ok) {
                const result = await response.json();

                if (result.error) {
                    alert(`Error: ${result.error}`);
                } else {
                    document.getElementById('churn-prediction').textContent = result.prediction;
                    document.getElementById('churn-probability').textContent = result.probability_churn;
                    document.getElementById('no-churn-probability').textContent = result.probability_no_churn;

                    predictionResultDiv.style.display = 'block'; 
                }
            } else {
                alert('An error occurred while fetching the prediction.');
            }

        } catch (error) {
            console.error('Fetch error:', error);
            alert('An unexpected error occurred.');
        }
    });
});
