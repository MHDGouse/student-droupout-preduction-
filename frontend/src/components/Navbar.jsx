import { NavLink } from 'react-router-dom'

export default function Navbar() {
    return (
        <nav className="navbar">
            <div className="navbar-brand">
                <div className="brand-icon">🎓</div>
                <span>DropoutIQ</span>
            </div>
            <div className="navbar-links">
                <NavLink
                    to="/"
                    end
                    className={({ isActive }) => `navbar-link${isActive ? ' active' : ''}`}
                >
                    Dashboard
                </NavLink>
                <NavLink
                    to="/predict"
                    className={({ isActive }) => `navbar-link${isActive ? ' active' : ''}`}
                >
                    Single Predict
                </NavLink>
                <NavLink
                    to="/batch"
                    className={({ isActive }) => `navbar-link${isActive ? ' active' : ''}`}
                >
                    Batch Upload
                </NavLink>
            </div>
        </nav>
    )
}
