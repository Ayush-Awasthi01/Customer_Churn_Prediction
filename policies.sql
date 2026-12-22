REVOKE ALL ON cw_users, cw_sessions, cw_reports, cw_audit FROM PUBLIC;
REVOKE ALL ON cw_users, cw_sessions, cw_reports, cw_audit FROM churn_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON cw_users, cw_sessions TO churn_app;
GRANT SELECT, INSERT, DELETE ON cw_reports, cw_audit TO churn_app;
ALTER TABLE cw_reports ENABLE ROW LEVEL SECURITY;
ALTER TABLE cw_audit ENABLE ROW LEVEL SECURITY;
CREATE POLICY cw_reports_owner ON cw_reports TO churn_app
    USING (user_id = current_setting('churn.user_id', true))
    WITH CHECK (user_id = current_setting('churn.user_id', true));
CREATE POLICY cw_audit_owner ON cw_audit TO churn_app
    USING (user_id = current_setting('churn.user_id', true))
    WITH CHECK (user_id = current_setting('churn.user_id', true));
