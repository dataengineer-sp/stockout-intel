# StockOut Intel -- dashboard container for Cloud Run
# The dashboard is a single self-contained static HTML file (data embedded
# inline), so the server just needs to serve it. nginx is the simplest,
# smallest option; Cloud Run only needs it to listen on $PORT.

FROM nginx:alpine

COPY app/index.html /usr/share/nginx/html/index.html

# Cloud Run injects PORT at runtime (defaults to 8080). Rewrite nginx's
# default listen directive to use it at container start.
ENV PORT=8080
RUN sed -i 's/listen\s*80;/listen 8080;/' /etc/nginx/conf.d/default.conf

EXPOSE 8080
CMD ["nginx", "-g", "daemon off;"]
