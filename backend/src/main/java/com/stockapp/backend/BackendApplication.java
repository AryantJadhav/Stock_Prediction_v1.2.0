package com.stockapp.backend;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

@SpringBootApplication
// Required for the session lifecycle: 09:10 prepare, 15:40 settle, 18:00
// consolidate. Without it the @Scheduled methods are silently never invoked --
// no error, the jobs simply never run and the buffer grows for ever.
@org.springframework.scheduling.annotation.EnableScheduling
public class BackendApplication {

    /**
     * Command-line jobs that must NOT bring up a web server.
     *
     * These run as ApplicationRunners inside the normal Spring context, which
     * by default also starts Tomcat on 8081. The app is usually already running
     * on that port -- that is the point of running a maintenance job against a
     * live database -- so the job died on "Port 8081 was already in use" before
     * reaching any of its own code.
     *
     * Stopping the server first would work and is the wrong instruction to give
     * anyone: a read-only survey has no reason to require downtime, and a repair
     * that needs the app stopped should say so itself rather than being enforced
     * by a port clash.
     *
     * Decided here rather than in a bean because the web-application type is
     * fixed before any bean is created.
     */
    private static final String[] HEADLESS_JOBS = { "--repair-dates" };

    public static void main(String[] args) {
        SpringApplication application = new SpringApplication(BackendApplication.class);
        for (String argument : args) {
            for (String job : HEADLESS_JOBS) {
                // Prefix match, so --repair-dates and --repair-dates=x both count.
                if (argument.equals(job) || argument.startsWith(job + "=")) {
                    application.setWebApplicationType(
                            org.springframework.boot.WebApplicationType.NONE);
                }
            }
        }
        application.run(args);
    }
}