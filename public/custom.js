console.log('🦁 ING Custom JS loaded!');

(function() {
    'use strict';
    
    function styleButtons() {
        // Style send button
        const sendBtn = document.getElementById('chat-submit');
        if (sendBtn) {
            sendBtn.style.setProperty('background-color', '#FF6200', 'important');
            sendBtn.style.setProperty('color', 'white', 'important');
            
            const svg = sendBtn.querySelector('svg');
            if (svg) {
                svg.style.setProperty('color', 'white', 'important');
                svg.style.setProperty('fill', 'white', 'important');
            }
        }
        
        console.log('✅ Button styling applied');
    }
    
    // Run button styling
    styleButtons();
    setInterval(styleButtons, 1000);
    
    // Also run on DOM ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', styleButtons);
    }
    
    // Watch for DOM changes
    const observer = new MutationObserver(styleButtons);
    if (document.body) {
        observer.observe(document.body, { childList: true, subtree: true });
    }
    
    console.log('✅ ING custom styling initialized!');
})();