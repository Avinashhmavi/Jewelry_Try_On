#!/bin/bash

# Docker startup script for Jewelry Try-On Application

echo "🚀 Starting Jewelry Try-On Docker Container..."

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Error: Docker is not running. Please start Docker first."
    exit 1
fi

# Check if docker-compose is available
if command -v docker-compose &> /dev/null; then
    COMPOSE_CMD="docker-compose"
elif command -v docker &> /dev/null && docker compose version &> /dev/null; then
    COMPOSE_CMD="docker compose"
else
    echo "❌ Error: docker-compose is not installed."
    exit 1
fi

# Build and start the container
echo "📦 Building Docker image..."
$COMPOSE_CMD build

echo "🎯 Starting container..."
$COMPOSE_CMD up -d

echo "✅ Container started successfully!"
echo ""
echo "🌐 Application is available at: http://localhost:5001"
echo ""
echo "📋 Useful commands:"
echo "   View logs:        $COMPOSE_CMD logs -f"
echo "   Stop container:   $COMPOSE_CMD down"
echo "   Restart:          $COMPOSE_CMD restart"
echo "   View status:      $COMPOSE_CMD ps"

