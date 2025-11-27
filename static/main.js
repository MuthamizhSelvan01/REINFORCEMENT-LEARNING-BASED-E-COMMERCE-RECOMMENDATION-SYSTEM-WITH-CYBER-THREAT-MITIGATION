// AI E-Commerce Platform - Main JavaScript

// Global variables
let searchTimeout;
let currentUser = null;

// Initialize application when DOM is loaded
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

// Main initialization function
function initializeApp() {
    console.log('🤖 AI E-Commerce Platform Initialized');
    
    // Initialize all components
    initializeSearch();
    initializeUserStats();
    initializeTooltips();
    initializeAnimations();
    initializeKeyboardShortcuts();
    
    // Update cart badge on page load
    updateCartBadge();
    
    // Set up periodic updates
    setInterval(updateUserStats, 30000); // Update stats every 30 seconds
}

// Search functionality
function initializeSearch() {
    const searchInput = document.getElementById('search-input');
    const mainSearchInput = document.getElementById('main-search');
    
    // Handle navbar search
    if (searchInput) {
        setupSearchSuggestions(searchInput, 'search-suggestions');
    }
    
    // Handle main page search
    if (mainSearchInput) {
        setupSearchSuggestions(mainSearchInput, 'search-suggestions-main');
    }
}

function setupSearchSuggestions(inputElement, datalistId) {
    if (!inputElement) return;
    
    inputElement.addEventListener('input', function() {
        const query = this.value.trim();
        
        clearTimeout(searchTimeout);
        searchTimeout = setTimeout(() => {
            if (query.length >= 2) {
                fetchSearchSuggestions(query, datalistId);
            }
        }, 300);
    });
    
    // Handle Enter key
    inputElement.addEventListener('keypress', function(e) {
        if (e.key === 'Enter' && this.value.trim()) {
            performSearch(this.value.trim());
        }
    });
}

function fetchSearchSuggestions(query, datalistId) {
    fetch(`/search_suggestions?q=${encodeURIComponent(query)}`)
        .then(response => response.json())
        .then(suggestions => {
            updateSearchSuggestions(suggestions, datalistId);
        })
        .catch(error => {
            console.error('Error fetching suggestions:', error);
        });
}

function updateSearchSuggestions(suggestions, datalistId) {
    const datalist = document.getElementById(datalistId);
    if (!datalist) return;
    
    datalist.innerHTML = '';
    suggestions.forEach(suggestion => {
        const option = document.createElement('option');
        option.value = suggestion;
        datalist.appendChild(option);
    });
}

function performSearch(query) {
    window.location.href = `/products?search=${encodeURIComponent(query)}`;
}

// User statistics and cart management
function initializeUserStats() {
    updateUserStats();
}

function updateUserStats() {
    fetch('/user_stats')
        .then(response => response.json())
        .then(data => {
            updateStatsDisplay(data);
        })
        .catch(error => {
            console.error('Error fetching user stats:', error);
        });
}

function updateStatsDisplay(stats) {
    // Update cart badge
    const cartBadge = document.getElementById('cart-badge');
    if (cartBadge) {
        cartBadge.textContent = stats.cart_count || 0;
        cartBadge.style.display = stats.cart_count > 0 ? 'inline' : 'none';
    }
    
    // Update other stat elements if they exist
    const likedCountEl = document.getElementById('liked-count');
    if (likedCountEl) {
        likedCountEl.textContent = stats.liked_count || 0;
    }
    
    const cartCountEl = document.getElementById('cart-count');
    if (cartCountEl) {
        cartCountEl.textContent = stats.cart_count || 0;
    }
}

function updateCartBadge(count) {
    const cartBadge = document.getElementById('cart-badge');
    if (cartBadge) {
        if (count !== undefined) {
            cartBadge.textContent = count;
            cartBadge.style.display = count > 0 ? 'inline' : 'none';
        } else {
            // Fetch current count
            updateUserStats();
        }
    }
}

// Product interaction functions
function recordProductAction(productId, action) {
    return fetch('/product_action', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            product_id: parseInt(productId),
            action: action
        })
    })
    .then(response => response.json())
    .then(data => {
        if (data.status === 'success') {
            // Update UI elements
            if (data.cart_count !== undefined) {
                updateCartBadge(data.cart_count);
            }
            
            // Show notification
            showNotification(data.message, 'success');
            
            // Update any other relevant UI elements
            updateProductInteractionUI(productId, action, data);
            
            return data;
        } else {
            throw new Error(data.message || 'Action failed');
        }
    })
    .catch(error => {
        console.error('Error recording action:', error);
        showNotification('An error occurred', 'error');
        throw error;
    });
}

function updateProductInteractionUI(productId, action, data) {
    // Update like button if it was a like action
    if (action === 'like') {
        const likeBtn = document.querySelector(`[data-product-id="${productId}"] .like-btn i`);
        if (likeBtn) {
            if (likeBtn.classList.contains('text-danger')) {
                likeBtn.classList.remove('text-danger');
                likeBtn.classList.add('text-muted');
            } else {
                likeBtn.classList.remove('text-muted');
                likeBtn.classList.add('text-danger');
            }
        }
    }
    
    // Update other UI elements as needed
    if (data.liked_count !== undefined) {
        const likedCountEl = document.getElementById('liked-count');
        if (likedCountEl) {
            likedCountEl.textContent = data.liked_count;
        }
    }
}

// Notification system
function showNotification(message, type = 'info', duration = 5000) {
    // Create notification element
    const notification = createNotificationElement(message, type);
    
    // Add to page
    const container = getNotificationContainer();
    container.appendChild(notification);
    
    // Show with animation
    setTimeout(() => {
        notification.classList.add('show');
    }, 100);
    
    // Auto-remove after duration
    setTimeout(() => {
        hideNotification(notification);
    }, duration);
    
    return notification;
}

function createNotificationElement(message, type) {
    const notification = document.createElement('div');
    notification.className = `toast align-items-center text-white bg-${getBootstrapColorClass(type)} border-0`;
    notification.setAttribute('role', 'alert');
    notification.setAttribute('aria-live', 'assertive');
    notification.setAttribute('aria-atomic', 'true');
    
    notification.innerHTML = `
        <div class="d-flex">
            <div class="toast-body">
                <i class="fas ${getNotificationIcon(type)} me-2"></i>
                ${message}
            </div>
            <button type="button" class="btn-close btn-close-white me-2 m-auto" 
                    onclick="hideNotification(this.closest('.toast'))"></button>
        </div>
    `;
    
    return notification;
}

function getNotificationContainer() {
    let container = document.getElementById('notification-container');
    if (!container) {
        container = document.createElement('div');
        container.id = 'notification-container';
        container.className = 'toast-container position-fixed bottom-0 end-0 p-3';
        container.style.zIndex = '1055';
        document.body.appendChild(container);
    }
    return container;
}

function hideNotification(notification) {
    notification.classList.remove('show');
    setTimeout(() => {
        if (notification.parentNode) {
            notification.parentNode.removeChild(notification);
        }
    }, 300);
}

function getBootstrapColorClass(type) {
    const colorMap = {
        'success': 'success',
        'error': 'danger',
        'warning': 'warning',
        'info': 'info'
    };
    return colorMap[type] || 'primary';
}

function getNotificationIcon(type) {
    const iconMap = {
        'success': 'fa-check-circle',
        'error': 'fa-exclamation-circle',
        'warning': 'fa-exclamation-triangle',
        'info': 'fa-info-circle'
    };
    return iconMap[type] || 'fa-bell';
}

// Toast utility function (for backwards compatibility)
function showToast(message, type) {
    showNotification(message, type);
}

// Loading states
function showLoading(element) {
    if (typeof element === 'string') {
        element = document.getElementById(element);
    }
    
    if (element) {
        element.classList.add('position-relative');
        
        const loadingOverlay = document.createElement('div');
        loadingOverlay.className = 'loading-overlay';
        loadingOverlay.innerHTML = `
            <div class="spinner-border text-primary" role="status">
                <span class="visually-hidden">Loading...</span>
            </div>
        `;
        
        element.appendChild(loadingOverlay);
    }
}

function hideLoading(element) {
    if (typeof element === 'string') {
        element = document.getElementById(element);
    }
    
    if (element) {
        const loadingOverlay = element.querySelector('.loading-overlay');
        if (loadingOverlay) {
            loadingOverlay.remove();
        }
    }
}

// Tooltips initialization
function initializeTooltips() {
    // Initialize Bootstrap tooltips
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
    
    // Add tooltips to common elements
    addDynamicTooltips();
}

function addDynamicTooltips() {
    // Add tooltips to like buttons
    document.querySelectorAll('.like-btn').forEach(btn => {
        if (!btn.hasAttribute('title')) {
            btn.setAttribute('title', 'Add to favorites');
            btn.setAttribute('data-bs-toggle', 'tooltip');
            new bootstrap.Tooltip(btn);
        }
    });
    
    // Add tooltips to cart buttons
    document.querySelectorAll('.cart-btn').forEach(btn => {
        if (!btn.hasAttribute('title')) {
            btn.setAttribute('title', 'Add to cart');
            btn.setAttribute('data-bs-toggle', 'tooltip');
            new bootstrap.Tooltip(btn);
        }
    });
}

// Animation initialization
function initializeAnimations() {
    // Animate elements when they come into view
    const observerOptions = {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    };
    
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('animate-in');
                observer.unobserve(entry.target);
            }
        });
    }, observerOptions);
    
    // Observe cards and other elements
    document.querySelectorAll('.card, .product-card, .recommendation-card').forEach(el => {
        el.classList.add('animate-on-scroll');
        observer.observe(el);
    });
}

// Keyboard shortcuts
function initializeKeyboardShortcuts() {
    document.addEventListener('keydown', function(e) {
        // Only handle shortcuts when not typing in input fields
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') {
            return;
        }
        
        // Ctrl/Cmd + K: Focus search
        if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
            e.preventDefault();
            const searchInput = document.getElementById('search-input') || document.getElementById('main-search');
            if (searchInput) {
                searchInput.focus();
            }
        }
        
        // Ctrl/Cmd + B: Go to cart
        if ((e.ctrlKey || e.metaKey) && e.key === 'b') {
            e.preventDefault();
            window.location.href = '/cart';
        }
        
        // Ctrl/Cmd + H: Go to favorites
        if ((e.ctrlKey || e.metaKey) && e.key === 'h') {
            e.preventDefault();
            window.location.href = '/liked';
        }
        
        // Escape: Close modals and clear search
        if (e.key === 'Escape') {
            // Close modals
            const openModals = document.querySelectorAll('.modal.show');
            openModals.forEach(modal => {
                bootstrap.Modal.getInstance(modal)?.hide();
            });
            
            // Clear search
            const searchInput = document.getElementById('search-input') || document.getElementById('main-search');
            if (searchInput && searchInput.value) {
                searchInput.value = '';
                searchInput.blur();
            }
        }
    });
}

// Utility functions
function formatPrice(price) {
    return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD'
    }).format(price);
}

function formatDate(date) {
    return new Intl.DateTimeFormat('en-US', {
        year: 'numeric',
        month: 'short',
        day: 'numeric'
    }).format(new Date(date));
}

function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

function throttle(func, limit) {
    let inThrottle;
    return function() {
        const args = arguments;
        const context = this;
        if (!inThrottle) {
            func.apply(context, args);
            inThrottle = true;
            setTimeout(() => inThrottle = false, limit);
        }
    };
}

// Local storage utilities
function saveToLocalStorage(key, data) {
    try {
        localStorage.setItem(key, JSON.stringify(data));
        return true;
    } catch (error) {
        console.warn('LocalStorage not available:', error);
        return false;
    }
}

function getFromLocalStorage(key, defaultValue = null) {
    try {
        const item = localStorage.getItem(key);
        return item ? JSON.parse(item) : defaultValue;
    } catch (error) {
        console.warn('Error reading from LocalStorage:', error);
        return defaultValue;
    }
}

function removeFromLocalStorage(key) {
    try {
        localStorage.removeItem(key);
        return true;
    } catch (error) {
        console.warn('Error removing from LocalStorage:', error);
        return false;
    }
}

// Performance monitoring
function measurePerformance(name, fn) {
    const start = performance.now();
    const result = fn();
    const end = performance.now();
    console.log(`${name} took ${end - start} milliseconds`);
    return result;
}

// Error handling
function handleError(error, context = 'Unknown') {
    console.error(`Error in ${context}:`, error);
    
    // Show user-friendly error message
    showNotification('Something went wrong. Please try again.', 'error');
    
    // In production, you might want to send this to an error tracking service
    // trackError(error, context);
}

// API utilities
function makeRequest(url, options = {}) {
    const defaultOptions = {
        headers: {
            'Content-Type': 'application/json',
        },
    };
    
    const mergedOptions = { ...defaultOptions, ...options };
    
    return fetch(url, mergedOptions)
        .then(response => {
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            return response.json();
        })
        .catch(error => {
            handleError(error, `API request to ${url}`);
            throw error;
        });
}

// Theme utilities
function getPreferredColorScheme() {
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function setTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    saveToLocalStorage('preferred-theme', theme);
}

function initializeTheme() {
    const savedTheme = getFromLocalStorage('preferred-theme');
    const preferredTheme = savedTheme || getPreferredColorScheme();
    setTheme(preferredTheme);
    
    // Listen for system theme changes
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
        if (!getFromLocalStorage('preferred-theme')) {
            setTheme(e.matches ? 'dark' : 'light');
        }
    });
}

// Accessibility utilities
function announceToScreenReader(message) {
    const announcement = document.createElement('div');
    announcement.setAttribute('aria-live', 'polite');
    announcement.setAttribute('aria-atomic', 'true');
    announcement.className = 'sr-only';
    announcement.textContent = message;
    
    document.body.appendChild(announcement);
    
    setTimeout(() => {
        document.body.removeChild(announcement);
    }, 1000);
}

function trapFocus(element) {
    const focusableElements = element.querySelectorAll(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
    );
    
    const firstElement = focusableElements[0];
    const lastElement = focusableElements[focusableElements.length - 1];
    
    element.addEventListener('keydown', (e) => {
        if (e.key === 'Tab') {
            if (e.shiftKey) {
                if (document.activeElement === firstElement) {
                    lastElement.focus();
                    e.preventDefault();
                }
            } else {
                if (document.activeElement === lastElement) {
                    firstElement.focus();
                    e.preventDefault();
                }
            }
        }
    });
    
    firstElement?.focus();
}

// Form validation utilities
function validateEmail(email) {
    const regex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    return regex.test(email);
}

function validatePassword(password) {
    // At least 8 characters, 1 uppercase, 1 lowercase, 1 number
    const regex = /^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)[a-zA-Z\d@$!%*?&]{8,}$/;
    return regex.test(password);
}

function showFieldError(field, message) {
    // Remove existing error
    const existingError = field.parentNode.querySelector('.field-error');
    if (existingError) {
        existingError.remove();
    }
    
    // Add new error
    const errorElement = document.createElement('div');
    errorElement.className = 'field-error text-danger small mt-1';
    errorElement.textContent = message;
    
    field.classList.add('is-invalid');
    field.parentNode.appendChild(errorElement);
}

function clearFieldError(field) {
    field.classList.remove('is-invalid');
    const error = field.parentNode.querySelector('.field-error');
    if (error) {
        error.remove();
    }
}

// Progressive Web App utilities
function registerServiceWorker() {
    if ('serviceWorker' in navigator) {
        navigator.serviceWorker.register('/sw.js')
            .then(registration => {
                console.log('SW registered:', registration);
            })
            .catch(registrationError => {
                console.log('SW registration failed:', registrationError);
            });
    }
}

// Device detection
function isMobile() {
    return window.innerWidth <= 768;
}

function isTouchDevice() {
    return 'ontouchstart' in window || navigator.maxTouchPoints > 0;
}

// Initialize touch-specific interactions
if (isTouchDevice()) {
    document.body.classList.add('touch-device');
}

// Page visibility API
document.addEventListener('visibilitychange', function() {
    if (document.hidden) {
        console.log('Page is now hidden');
        // Pause animations, stop timers, etc.
    } else {
        console.log('Page is now visible');
        // Resume animations, restart timers, refresh data
        updateUserStats();
    }
});

// Online/offline detection
window.addEventListener('online', function() {
    showNotification('Back online!', 'success');
    updateUserStats();
});

window.addEventListener('offline', function() {
    showNotification('You are now offline', 'warning');
});

// Export functions for use in other files
window.AIECommerce = {
    recordProductAction,
    showNotification,
    showToast,
    updateCartBadge,
    updateUserStats,
    showLoading,
    hideLoading,
    makeRequest,
    handleError,
    formatPrice,
    formatDate,
    validateEmail,
    validatePassword,
    showFieldError,
    clearFieldError,
    debounce,
    throttle,
    announceToScreenReader,
    trapFocus
};

// Add CSS for animations
const animationCSS = `
.animate-on-scroll {
    opacity: 0;
    transform: translateY(20px);
    transition: opacity 0.6s ease, transform 0.6s ease;
}

.animate-in {
    opacity: 1;
    transform: translateY(0);
}

.sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
}

.field-error {
    animation: shake 0.5s ease-in-out;
}

@keyframes shake {
    0%, 100% { transform: translateX(0); }
    25% { transform: translateX(-5px); }
    75% { transform: translateX(5px); }
}

.touch-device .btn:hover {
    transform: none;
}

.touch-device .card:hover {
    transform: none;
}
`;

// Add the CSS to the page
const styleSheet = document.createElement('style');
styleSheet.textContent = animationCSS;
document.head.appendChild(styleSheet);